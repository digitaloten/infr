# Model tests can still pass without their model

2026-12-24.

A skipped test passes, and several ways of skipping are left. Read in the code
on 2026-12-24; nothing was run.

- **A valid but wrong repo id or file name**, a renamed file among them, reads
  as not downloaded: `infr_hub::test_support::cached_file` refuses only an id
  the store cannot hold.
- **A failing `Store::discover`** is a skip too, in the same function.
- **`INFR_TEST_REQUIRE_MODELS=1` lets an optional model skip**, by its rules
  (`infr_testkit::RequireModels`); only `all` fails it.
- **`position_0_matches_the_reference`** passes with none of its models cached
  and the variable unset.
- **`real_model_if_path_set`** (`infr-gguf`) returns with no skip line when
  `INFR_TEST_GGUF` is unset, and does not read `INFR_TEST_REQUIRE_MODELS`.
- **`measure_gpu_tolerance` and `measure_precision`** pass when
  `INFR_TOL_MODELS` or `INFR_PRECISION_MODELS` is unset.
- **Too little host or device memory is a skip as well**, whatever
  `INFR_TEST_REQUIRE_MODELS` says: `forced::deep_device_for` and
  `resident_device_for` print `skip:` and the test passes. Seen on 2026-12-26 on
  an Arc A750 machine: `measure_gpu_tolerance` with `INFR_TOL_DEPTH=3700` and
  `INFR_TEST_REQUIRE_MODELS=1` needed 8.3 GB, found 6.1 GB and exited 0. Such a
  skip should fail wherever a missing model does.
- **Nothing stops a test from calling `Store::snapshot_file` directly**, which
  goes round the id check.

The related case of one test that skips on every runner is
[`sidecar-tokenizer-test`](sidecar-tokenizer-test.md).
