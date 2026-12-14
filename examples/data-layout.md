# External Data Layout

HiRS-Agent does not distribute datasets. Pass the root of a local data directory through `--data-root` or `configs/runtime.yaml`.

The tool servers accept absolute input paths. A practical layout is:

```text
data-root/
  scene_001/
    red.tif
    nir.tif
    thermal.tif
  scene_002/
    red.tif
    nir.tif
```

Generated rasters are written beneath `runtime/outputs/` by default, never into the external data directory.
