__all__ = ['Driver', 'Image', 'ImageLevel', 'PartMixin']

import re
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import starmap
from typing import TYPE_CHECKING, Self, final

import cv2
import numpy as np
from glow import aceil, afloor, map_n

from bipl import env
from bipl._types import HasPartsAbc, Patch, Shape, Span, Tile
from bipl.ops import get_fusion, normalize_loc, resize
from bipl.ops._util import keep3d, padslice

from ._util import round2

if TYPE_CHECKING:
    from ._util import Icc

_REGISTRY: dict[re.Pattern, list[type['Driver']]] = {}
_MIN_TILE = 256


@dataclass(frozen=True)
class Image:  # TODO: use Image everywhere
    shape: Shape
    dtype = np.dtype(np.uint8)
    post: list[Callable[[np.ndarray], np.ndarray]] = field(
        default_factory=list
    )
    key: str | None = None

    def __getitem__(self, key: slice | tuple[slice, ...]) -> np.ndarray:
        """Retrieve sub-image as array from set location"""
        spans = normalize_loc(key, self.shape)
        return padslice(self.numpy(), *spans)

    def numpy(self) -> np.ndarray:
        """Converts to ndarray"""
        raise NotImplementedError

    @final
    def __array__(self) -> np.ndarray:
        """numpy.array compatibility"""
        return self.numpy()

    def apply(self, fn: Callable[[np.ndarray], np.ndarray]) -> Self:
        return replace(self, post=[*self.post, fn])

    def _postprocess(self, im: np.ndarray) -> np.ndarray:
        for fn in self.post:
            im = fn(im)
        return im

    @property
    def icc(self) -> 'Icc | None':
        return None

    def part(self, *loc: Span) -> np.ndarray:
        """Reads crop of LOD. Overridable"""
        return padslice(self.numpy(), *loc)

    def parts(
        self, locs: Sequence[tuple[Span, ...]], max_workers: int = 0
    ) -> Iterator[Patch]:
        im = self.numpy()
        for loc in locs:
            yield Patch(loc, padslice(im, *loc))

    def rescale(self, scale: float) -> 'Image':
        """
        Rescales image to set `scale`. Downscales if `scale` is less then 1,
        upscales otherwise.
        """
        if scale == 1:
            return self

        post = self.post
        if isinstance(self, ProxyImage | ProxyLevel):
            scale = self.scale * scale
            base = self.base
        else:
            base = self
            if isinstance(base, ChainedImage) and base.prev:
                base = replace(base, prev=replace(base.prev, post=[]))
            base = replace(base, post=[])

        h, w, c = base.shape
        h, w = round(h * scale), round(w * scale)  # TODO: round/ceil/floor ?

        # Downscale to more then 2x
        if isinstance(base, ImageLevel) and scale <= 0.5:
            # NOTE: to use this datapath we must
            # - have 4^k downsamples (seen only in SVS)
            # - fail `octave()` call - always succedes unless SVS is choked
            #   (0s in tile sizes)
            downsample = 2 ** (int(1 / scale).bit_length() - 1)
            r_tile = max(_MIN_TILE // downsample, 1)
            bh, bw, bc = base.shape
            bh, bw = (
                (bh + downsample - 1) // downsample,
                (bw + downsample - 1) // downsample,
            )

            scale *= downsample
            base = TiledProxyLevel(
                (bh, bw, bc), base=base, downsample=downsample, r_tile=r_tile
            )

        if scale == 1 or base.shape == (h, w, c):
            # Inject `post` back
            if isinstance(base, ChainedImage) and base.prev:
                base = replace(base, prev=replace(base.prev, post=post))
            return replace(base, post=post)

        return (
            ProxyLevel((h, w, c), post, None, scale=scale, base=base)
            if isinstance(base, ImageLevel)
            else ProxyImage((h, w, c), post, base.key, scale=scale, base=base)
        )

    def decimate(self, dst: float, src: int = 1) -> tuple[int, Self]:
        """Tries to create a new Image having `dst` magnification.

        Accepts `src` as initial and `dst` as target magnifications.
        Resulting image could have magnification less then target `dst`.
        """
        # By default, image could not be decimated, unless you read it in full
        return (src, self)


@dataclass(frozen=True, kw_only=True)
class ChainedImage(Image):
    prev: Image | None = None


@final
@dataclass(frozen=True, kw_only=True)
class ProxyImage(Image):
    scale: float
    base: Image

    def numpy(self) -> np.ndarray:
        i = self.base.numpy()
        h, w = self.shape[:2]
        if not i.size:
            return np.empty((h, w, *i.shape[2:]), i.dtype)

        o = resize(i, (h, w))
        return self._postprocess(o)


class PartMixin(HasPartsAbc):
    @final
    def part(self, *loc: Span) -> np.ndarray:
        [(_, a)] = self.parts([loc])
        return a


@dataclass(frozen=True)
class ImageLevel(Image):
    key = None

    @final
    def __getitem__(self, key: slice | tuple[slice, ...]) -> np.ndarray:
        """Retrieve sub-image as array from set location"""
        y_loc, x_loc, (c_lo, c_hi) = normalize_loc(key, self.shape)
        a = self.part(y_loc, x_loc)
        return a[:, :, c_lo:c_hi]

    def numpy(self) -> np.ndarray:
        """Retrieve whole image as array"""
        return self[:, :]

    def parts(
        self, locs: Sequence[tuple[Span, ...]], max_workers: int = 0
    ) -> Iterator[Patch]:
        return map_n(
            lambda loc: Patch(loc, self.part(*loc)),
            locs,
            max_workers=max_workers,
        )

    def _unpack_2d_loc(
        self, *loc: Span
    ) -> tuple[np.ndarray, np.ndarray, Shape]:
        box = np.array(loc)  # box[axis, {start, stop}]

        # Slices guarantied to be within image shape
        h, w = self.shape[:2]
        valid_box = box.clip(0, [[h], [w]])

        # Full output shape
        out_shape = tuple((box @ [-1, 1]).tolist())
        return box, valid_box, out_shape

    @staticmethod
    def _expand(
        im: np.ndarray,
        valid_box: np.ndarray,
        box: np.ndarray,
        bg_color: np.ndarray,
    ) -> np.ndarray:
        offsets = np.abs(valid_box - box)
        if offsets.any():
            top, bottom, left, right = offsets.ravel().tolist()
            im = cv2.copyMakeBorder(
                im,
                top,
                bottom,
                left,
                right,
                borderType=cv2.BORDER_CONSTANT,
                value=bg_color.tolist(),
            )
            im = keep3d(im)
        return np.ascontiguousarray(im)


@final
@dataclass(frozen=True, kw_only=True)
class ProxyLevel(PartMixin, ImageLevel):
    scale: float
    base: ImageLevel

    @property
    def interpolation(self) -> int:
        # return cv2.INTER_LINEAR if self.scale >= 0.5 else cv2.INTER_AREA
        return cv2.INTER_LINEAR

    def parts(
        self, locs: Sequence[tuple[Span, ...]], max_workers: int = 0
    ) -> Iterator[Patch]:
        scale = 1 / self.scale
        o_locs = np.asarray(locs, 'i')  # (n yx lo/hi)
        n = o_locs.shape[0]

        i_locs_f = o_locs * scale
        i_locs = np.stack(  # (n yx lo/hi)
            [afloor(i_locs_f[:, :, 0], 'i'), aceil(i_locs_f[:, :, 1], 'i')],
            -1,
        )
        sizes = o_locs @ [-1, 1]  # (n yx)

        # Transformation matrix, (n xy xyc)
        mats = np.zeros((n, 2, 3), 'f')
        mats[:, 0, 0] = scale
        mats[:, 1, 1] = scale
        mats[:, :, 2] = (
            i_locs_f[:, ::-1, 0] - i_locs[:, ::-1, 0] + (scale - 1) / 2
        )

        # Map input -> output
        i_locs_lst: list[tuple[Span, ...]]
        o_locs_lst: list[tuple[Span, ...]]
        i_locs_lst = [tuple(map(tuple, loc)) for loc in i_locs.tolist()]
        o_locs_lst = [tuple(map(tuple, loc)) for loc in o_locs.tolist()]
        i2o = dict(zip(i_locs_lst, zip(o_locs_lst, sizes.tolist(), mats)))

        kwargs = {
            'flags': self.interpolation | cv2.WARP_INVERSE_MAP,
            'borderMode': cv2.BORDER_CONSTANT,
        }

        # TODO: make this parallel
        # FIXME: aliases at large scales
        def resample(iyx: tuple[Span, ...], i: np.ndarray) -> Patch:
            oyx, (h, w), mat = i2o[iyx]
            if not i.size:
                o = np.empty((h, w, *i.shape[2:]), i.dtype)
            else:
                o = cv2.warpAffine(i, mat, (w, h), **kwargs)  # type: ignore
                o = keep3d(o)
            return Patch(oyx, self._postprocess(o))

        return starmap(resample, self.base.parts(i_locs_lst, max_workers))


@final
@dataclass(frozen=True, kw_only=True)
class TiledProxyLevel(PartMixin, ImageLevel):
    base: ImageLevel
    downsample: int
    r_tile: int

    def parts(
        self, locs: Sequence[tuple[Span, ...]], max_workers: int = 0
    ) -> Generator[Patch]:
        # TODO: make `resize` & `postprocess` parallel
        for loc, a in zip(locs, self._parts(locs, max_workers)):
            yield Patch(loc, self._postprocess(a))

    def _parts(
        self, locs: Sequence[tuple[Span, ...]], max_workers: int = 0
    ) -> Generator[np.ndarray]:
        locs_a = np.asarray(locs, 'i')  # (n yx lo/hi)
        s_locs = locs_a * self.downsample  # (n yx lo/hi)
        r_shapes = locs_a @ [-1, 1]  # (n yx)
        _, _, c = self.shape

        if not env.BIPL_TILED_POOLING:
            # Iterate over base, then resize
            pit = self.base.parts(s_locs.tolist(), max_workers)
            for p, r_shape in zip(pit, r_shapes.tolist()):
                # NOTE: resize is not concurrent
                yield resize(p.data, r_shape)
            return

        r_tile = self.r_tile
        s_tile = r_tile * self.downsample

        loc_ids: list[int] = []
        tgrids: list[np.ndarray] = []
        base_locs: list[tuple[Span, ...]] = []
        for i, s_loc in enumerate(s_locs):  # (yx lo/hi)
            ty, tx = (s_loc @ [-1, 1] + s_tile - 1) // s_tile
            tgrid = np.mgrid[:ty, :tx].reshape(2, -1).T  # (n yx)

            # (n yx lo/hi)
            st_locs = (
                (tgrid * s_tile + s_loc[..., 0])[..., None] + [0, s_tile]
            ).clip(
                *s_loc[None].T  # (yx lo/hi) -> lo(yx 1), hi(yx 1)
            )
            base_locs.extend(st_locs.tolist())
            loc_ids.extend(i for _ in tgrid)
            tgrids.append(tgrid)

        bufs: dict[int, list[np.ndarray]] = {i: [] for i, _ in enumerate(locs)}

        def build_part(i: int, buf: list[np.ndarray]) -> np.ndarray:
            r_shape = r_shapes[i]
            if buf:
                tgrid = tgrids[i]
                it = map(Tile, tgrid.tolist(), (tgrid * r_tile).tolist(), buf)
                # Stack tiles clipping out-of-shape regions
                image = get_fusion(it, r_shape)
                assert image is not None
            else:
                image = np.empty((*r_shape, c), self.dtype)
            return image

        # Iterate over base in tiles, resize, then stack via fusion
        # Should be effective for large downsamples of large levels (i.e. NDPI)
        prev = 0
        for i, (_, a) in zip(loc_ids, self.base.parts(base_locs, max_workers)):
            # NOTE: resize & fusion are not concurrent
            # Update buffer & yield done items on jumps
            bufs[i].append(resize(a, (r_tile, r_tile)))
            while prev != i:
                yield build_part(prev, bufs.pop(prev))
                prev += 1

        for i, buf in bufs.items():  # Finalize remaining
            yield build_part(i, buf)


class Driver:
    def get_mpp(self) -> float | None:
        raise NotImplementedError

    @final
    @classmethod
    def register(cls, regex: str) -> None:
        """Registers type builder for extensions. Last call takes precedence"""
        _REGISTRY.setdefault(re.compile(regex), []).append(cls)

    @final
    @staticmethod
    def find(path: str) -> list[type['Driver']]:
        lpath = path.lower()
        tps: dict[type[Driver], None] = {}
        for pat, tps_ in _REGISTRY.items():
            if pat.match(lpath):
                for tp in tps_:
                    tps[tp] = None
        return [*tps]

    def __init__(self, path: str) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        """Count of indexed images, usually resolution images"""
        return 0

    def __getitem__(self, index: int) -> Image | None:
        """Gives indexed image"""
        raise NotImplementedError

    def named_items(self) -> dict[str, Image]:
        keys = self.keys()
        return {k: self.get(k) for k in keys}

    def keys(self) -> list[str]:
        """Names of associated images"""
        return []

    def get(self, key: str) -> Image:
        """Get assosiated image by key"""
        raise NotImplementedError

    @property
    def bbox(self) -> tuple[slice, ...]:
        return slice(None), slice(None)

    def build_pyramid(
        self, levels: Sequence[Image]
    ) -> tuple[tuple[int, ...], list[Image]]:
        if not levels:
            raise TypeError('No tiled layers present')

        full, *rest = levels
        pyramid = {1: full}
        for lv in rest:
            ds = round2(full.shape[0] / lv.shape[0])
            pyramid[ds] = lv

        downsamples = tuple(sorted(pyramid))
        levels = [pyramid[ds] for ds in downsamples]
        return downsamples, levels
