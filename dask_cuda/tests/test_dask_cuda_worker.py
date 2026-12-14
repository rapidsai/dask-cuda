# SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import absolute_import, division, print_function

import os
import pkgutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from distributed import Client, wait
from distributed.system import MEMORY_LIMIT
from distributed.utils_test import cleanup, loop, loop_in_thread, popen  # noqa: F401

from dask_cuda.cuda_worker import CUDAWorker
from dask_cuda.plugins import RMMSetup
from dask_cuda.utils import (
    get_cluster_configuration,
    get_device_total_memory,
    get_gpu_count_mig,
    get_gpu_uuid,
    get_n_gpus,
    has_device_memory_resource,
    wait_workers,
)
from dask_cuda.worker_common import worker_data_function


@patch.dict(
    os.environ,
    {"CUDA_VISIBLE_DEVICES": "0,3,7,8", "DASK_CUDA_TEST_DISABLE_DEVICE_SPECIFIC": "1"},
)
def test_cuda_visible_devices(loop):  # noqa: F811
    with popen(["dask", "scheduler", "--port", "9359", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9359",
                "--host",
                "127.0.0.1",
                "--no-dashboard",
                "--worker-class",
                "dask_cuda.utils_test.MockWorker",
            ],
        ):
            with Client("127.0.0.1:9359", loop=loop) as client:
                assert wait_workers(client, n_gpus=4)

                def get_visible_devices():
                    return os.environ["CUDA_VISIBLE_DEVICES"]

                # verify 4 workers with the 4 expected CUDA_VISIBLE_DEVICES
                result = client.run(get_visible_devices)
                expected = {"0,3,7,8": 1, "3,7,8,0": 1, "7,8,0,3": 1, "8,0,3,7": 1}
                for v in result.values():
                    del expected[v]

                assert len(expected) == 0


def test_memory_limit_and_nthreads(loop):  # noqa: F811
    nthreads = 4

    device_memory_limit_args = []
    if has_device_memory_resource():
        device_memory_limit_args = ["--device-memory-limit", "1 MB"]

    with popen(["dask", "scheduler", "--port", "9359", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9359",
                "--host",
                "127.0.0.1",
                *device_memory_limit_args,
                "--nthreads",
                str(nthreads),
                "--no-dashboard",
                "--worker-class",
                "dask_cuda.utils_test.MockWorker",
            ],
        ):
            with Client("127.0.0.1:9359", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                def get_visible_devices():
                    return os.environ["CUDA_VISIBLE_DEVICES"]

                workers = client.scheduler_info(n_workers=-1)["workers"]
                for w in workers.values():
                    assert w["memory_limit"] == MEMORY_LIMIT // len(workers)


def test_rmm_pool(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-pool-size",
                "2 GB",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource())
                )
                for v in memory_resource_type.values():
                    assert v is rmm.mr.PoolMemoryResource


def test_rmm_managed(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-managed-memory",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource())
                )
                for v in memory_resource_type.values():
                    assert v is rmm.mr.ManagedMemoryResource


def test_rmm_async(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-async",
                "--rmm-release-threshold",
                "3 GB",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource())
                )
                for v in memory_resource_type.values():
                    assert v is rmm.mr.CudaAsyncMemoryResource

                ret = get_cluster_configuration(client)
                wait(ret)
                assert ret["[plugin] RMMSetup"]["initial_pool_size"] is None
                assert ret["[plugin] RMMSetup"]["release_threshold"] == 3000000000


def test_rmm_async_with_maximum_pool_size(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-async",
                "--rmm-release-threshold",
                "3 GB",
                "--rmm-maximum-pool-size",
                "4 GB",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_types = client.run(
                    lambda: (
                        type(rmm.mr.get_current_device_resource()),
                        type(rmm.mr.get_current_device_resource().get_upstream()),
                    )
                )
                for v in memory_resource_types.values():
                    memory_resource_type, upstream_memory_resource_type = v
                    assert memory_resource_type is rmm.mr.LimitingResourceAdaptor
                    assert (
                        upstream_memory_resource_type is rmm.mr.CudaAsyncMemoryResource
                    )

                ret = get_cluster_configuration(client)
                wait(ret)
                assert ret["[plugin] RMMSetup"]["initial_pool_size"] is None
                assert ret["[plugin] RMMSetup"]["release_threshold"] == 3000000000
                assert ret["[plugin] RMMSetup"]["maximum_pool_size"] == 4000000000


def test_rmm_logging(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-pool-size",
                "2 GB",
                "--rmm-log-directory",
                ".",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource())
                )
                for v in memory_resource_type.values():
                    assert v is rmm.mr.LoggingResourceAdaptor


def test_cudf_spill_disabled(loop):  # noqa: F811
    cudf = pytest.importorskip("cudf")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                cudf_spill = client.run(
                    cudf.get_option,
                    "spill",
                )
                for v in cudf_spill.values():
                    assert v is False

                cudf_spill_stats = client.run(cudf.get_option, "spill_stats")
                for v in cudf_spill_stats.values():
                    assert v == 0


@pytest.mark.skip_if_no_device_memory(
    "Devices without dedicated memory resources cannot enable cuDF spill"
)
def test_cudf_spill_env_var(loop, monkeypatch):  # noqa: F811
    cudf = pytest.importorskip("cudf")
    monkeypatch.setenv("CUDF_SPILL", "on")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--no-dashboard",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                cudf_spill = client.run(cudf.get_option, "spill")
                for v in cudf_spill.values():
                    assert v is True


@pytest.mark.skip_if_no_device_memory(
    "Devices without dedicated memory resources cannot enable cuDF spill"
)
def test_cudf_spill(loop):  # noqa: F811
    cudf = pytest.importorskip("cudf")

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--no-dashboard",
                "--enable-cudf-spill",
                "--cudf-spill-stats",
                "2",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                cudf_spill = client.run(cudf.get_option, "spill")
                for v in cudf_spill.values():
                    assert v is True

                cudf_spill_stats = client.run(cudf.get_option, "spill_stats")
                for v in cudf_spill_stats.values():
                    assert v == 2


@pytest.mark.skip_if_device_memory(
    "Devices with dedicated memory resources cannot test error"
)
def test_cudf_spill_no_dedicated_memory_error():
    pytest.importorskip("cudf")

    ret = subprocess.run(
        ["dask", "cuda", "worker", "127.0.0.1:9369", "--enable-cudf-spill"],
        capture_output=True,
    )

    assert ret.returncode != 0
    assert (
        b"cuDF spilling is not supported on devices without dedicated memory"
        in ret.stderr
    )


@pytest.mark.parametrize("enable_cudf_spill", [None, True])
def test_cudf_spill_env_var_no_dedicated_memory_error(monkeypatch, enable_cudf_spill):
    monkeypatch.setenv("CUDF_SPILL", "on")
    data = worker_data_function(enable_cudf_spill=enable_cudf_spill)

    with patch("dask_cuda.worker_common.has_device_memory_resource", lambda _: False):
        with pytest.raises(ValueError, match="cuDF spilling is not supported"):
            data(0)


def test_cudf_spill_explicit_false_overrides_env_var(monkeypatch):
    monkeypatch.setenv("CUDF_SPILL", "on")
    data = worker_data_function(enable_cudf_spill=False, memory_limit=None)

    with patch("dask_cuda.worker_common.has_device_memory_resource", lambda _: False):
        data(0)


@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
def test_dashboard_address(loop):  # noqa: F811
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--dashboard-address",
                "127.0.0.1:9370",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                dashboard_addresses = client.run(
                    lambda dask_worker: dask_worker._dashboard_address
                )
                for v in dashboard_addresses.values():
                    assert v == "127.0.0.1:9370"


def test_unknown_argument():
    ret = subprocess.run(
        ["dask", "cuda", "worker", "--my-argument"], capture_output=True
    )
    assert ret.returncode != 0
    assert b"Scheduler address: --my-argument" in ret.stderr


@pytest.mark.xfail(reason="https://github.com/rapidsai/dask-cuda/issues/1441")
@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
def test_pre_import(loop):  # noqa: F811
    module = None

    # Pick a module that isn't currently loaded
    for m in pkgutil.iter_modules():
        if m.ispkg and m.name not in sys.modules.keys():
            module = m.name
            break

    if module is None:
        pytest.skip("No module found that isn't already loaded")

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--pre-import",
                module,
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                imported = client.run(lambda: module in sys.modules)
                assert all(imported)


@pytest.mark.timeout(20)
@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
def test_pre_import_not_found():
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        ret = subprocess.run(
            ["dask", "cuda", "worker", "127.0.0.1:9369", "--pre-import", "my_module"],
            capture_output=True,
        )
        assert ret.returncode != 0
        assert b"ModuleNotFoundError: No module named 'my_module'" in ret.stderr


def test_cuda_mig_visible_devices_and_memory_limit_and_nthreads(loop):  # noqa: F811
    uuids = get_gpu_count_mig(return_uuids=True)[1]
    # test only with some MIG Instances assuming the test bed
    # does not have a huge number of mig instances
    if len(uuids) > 0:
        cuda_visible_devices = ",".join([i.decode("utf-8") for i in uuids])
    else:
        pytest.skip("No MIG devices found")

    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": cuda_visible_devices}):
        nthreads = len(cuda_visible_devices)
        with popen(["dask", "scheduler", "--port", "9359", "--no-dashboard"]):
            with popen(
                [
                    "dask",
                    "cuda",
                    "worker",
                    "127.0.0.1:9359",
                    "--host",
                    "127.0.0.1",
                    "--nthreads",
                    str(nthreads),
                    "--no-dashboard",
                    "--worker-class",
                    "dask_cuda.utils_test.MockWorker",
                ]
            ):
                with Client("127.0.0.1:9359", loop=loop) as client:
                    assert wait_workers(client, n_gpus=len(uuids))
                    # Check to see if all workers are up and
                    # CUDA_VISIBLE_DEVICES cycles properly

                    def get_visible_devices():
                        return os.environ["CUDA_VISIBLE_DEVICES"]

                    result = client.run(get_visible_devices)
                    wait(result)
                    assert all(len(v.split(",")) == len(uuids) for v in result.values())
                    for i in range(len(uuids)):
                        assert set(
                            bytes(v.split(",")[i], "utf-8") for v in result.values()
                        ) == set(uuids)


def test_cuda_visible_devices_uuid(loop):  # noqa: F811
    gpu_uuid = get_gpu_uuid(0)

    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": gpu_uuid}):
        with popen(["dask", "scheduler", "--port", "9359", "--no-dashboard"]):
            with popen(
                [
                    "dask",
                    "cuda",
                    "worker",
                    "127.0.0.1:9359",
                    "--host",
                    "127.0.0.1",
                    "--no-dashboard",
                    "--worker-class",
                    "dask_cuda.utils_test.MockWorker",
                ]
            ):
                with Client("127.0.0.1:9359", loop=loop) as client:
                    assert wait_workers(client, n_gpus=1)

                    result = client.run(lambda: os.environ["CUDA_VISIBLE_DEVICES"])
                    assert list(result.values())[0] == gpu_uuid


def test_rmm_track_allocations(loop):  # noqa: F811
    rmm = pytest.importorskip("rmm")
    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--rmm-pool-size",
                "2 GB",
                "--no-dashboard",
                "--rmm-track-allocations",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                memory_resource_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource())
                )
                for v in memory_resource_type.values():
                    assert v is rmm.mr.TrackingResourceAdaptor

                memory_resource_upstream_type = client.run(
                    lambda: type(rmm.mr.get_current_device_resource().upstream_mr)
                )
                for v in memory_resource_upstream_type.values():
                    assert v is rmm.mr.PoolMemoryResource


@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
def test_get_cluster_configuration(loop):  # noqa: F811
    pytest.importorskip("rmm")

    device_memory_limit_args = []
    if has_device_memory_resource():
        device_memory_limit_args += ["--device-memory-limit", "30 B"]

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                *device_memory_limit_args,
                "--rmm-pool-size",
                "2 GB",
                "--rmm-maximum-pool-size",
                "3 GB",
                "--no-dashboard",
                "--rmm-track-allocations",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                ret = get_cluster_configuration(client)
                wait(ret)
                assert ret["[plugin] RMMSetup"]["initial_pool_size"] == 2000000000
                assert ret["[plugin] RMMSetup"]["maximum_pool_size"] == 3000000000
                if has_device_memory_resource():
                    assert ret["device-memory-limit"] == 30


@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
@pytest.mark.skip_if_no_device_memory(
    "Devices without dedicated memory resources do not support fractional limits"
)
def test_worker_fraction_limits(loop):  # noqa: F811
    pytest.importorskip("rmm")

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        with popen(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--host",
                "127.0.0.1",
                "--device-memory-limit",
                "0.1",
                "--rmm-pool-size",
                "0.2",
                "--rmm-maximum-pool-size",
                "0.3",
                "--no-dashboard",
                "--rmm-track-allocations",
            ]
        ):
            with Client("127.0.0.1:9369", loop=loop) as client:
                assert wait_workers(client, n_gpus=get_n_gpus())

                device_total_memory = client.run(get_device_total_memory)
                wait(device_total_memory)
                _, device_total_memory = device_total_memory.popitem()

                ret = get_cluster_configuration(client)
                wait(ret)

                assert ret["device-memory-limit"] == int(device_total_memory * 0.1)
                assert (
                    ret["[plugin] RMMSetup"]["initial_pool_size"]
                    == (device_total_memory * 0.2) // 256 * 256
                )
                assert (
                    ret["[plugin] RMMSetup"]["maximum_pool_size"]
                    == (device_total_memory * 0.3) // 256 * 256
                )


@pytest.mark.parametrize(
    "argument", ["pool_size", "maximum_pool_size", "release_threshold"]
)
@pytest.mark.skip_if_device_memory(
    "Devices with dedicated memory resources cannot test error"
)
def test_worker_fraction_limits_no_dedicated_memory(argument):
    if argument == "pool_size":
        argument_list = ["--rmm-pool-size", "0.1"]
    elif argument == "maximum_pool_size":
        argument_list = ["--rmm-pool-size", "1 GiB", "--rmm-maximum-pool-size", "0.1"]
    else:
        argument_list = ["--rmm-async", "--rmm-release-threshold", "0.1"]

    with popen(["dask", "scheduler", "--port", "9369", "--no-dashboard"]):
        ret = subprocess.run(
            ["dask", "cuda", "worker", "127.0.0.1:9369", *argument_list],
            capture_output=True,
        )

        assert ret.returncode != 0
        assert (
            b"Fractional of total device memory not supported in devices without a "
            b"dedicated memory resource" in ret.stderr
        )


@patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
def test_worker_timeout():
    ret = subprocess.run(
        [
            "dask",
            "cuda",
            "worker",
            "192.168.1.100:7777",
            "--death-timeout",
            "1",
        ],
        text=True,
        encoding="utf8",
        capture_output=True,
    )

    assert "closing nanny at" in ret.stderr.lower()

    # Depending on the environment, the error raised may be different
    try:
        assert "reason: failure-to-start-" in ret.stderr.lower()
        assert "timeouterror" in ret.stderr.lower()
    except AssertionError:
        assert "reason: nanny-close" in ret.stderr.lower()

    assert ret.returncode == 0


@pytest.mark.parametrize("enable_cudf_spill_warning", [False, True])
def test_worker_cudf_spill_warning(enable_cudf_spill_warning):  # noqa: F811
    pytest.importorskip("rmm")

    environ = {"CUDA_VISIBLE_DEVICES": "0"}
    if not enable_cudf_spill_warning:
        environ["DASK_CUDF_SPILL_WARNING"] = "False"

    with patch.dict(os.environ, environ):
        ret = subprocess.run(
            [
                "dask",
                "cuda",
                "worker",
                "127.0.0.1:9369",
                "--enable-cudf-spill",
                "--death-timeout",
                "1",
            ],
            capture_output=True,
        )
        if enable_cudf_spill_warning:
            if has_device_memory_resource():
                assert b"UserWarning: cuDF spilling is enabled" in ret.stderr
            else:
                assert (
                    b"cuDF spilling is not supported on devices without dedicated "
                    b"memory" in ret.stderr
                )
        else:
            assert b"UserWarning: cuDF spilling is enabled" not in ret.stderr


def test_rmm_setup_memory_pool_validation():
    plugin = RMMSetup(
        initial_pool_size=None,
        maximum_pool_size="2 GB",
        managed_memory=False,
        async_alloc=True,
        release_threshold=None,
        log_directory=None,
        track_allocations=False,
        external_lib_list=None,
    )
    assert plugin.initial_pool_size is None
    assert plugin.maximum_pool_size == "2 GB"


@pytest.mark.parametrize(
    "visible_devices,expected_indices",
    [
        ("0,1", [0, 1]),
        ("0,3,7,8", [0, 3, 7, 8]),
    ],
)
def test_cuda_worker_nvml_device_index(visible_devices, expected_indices):
    plugin_device_indices = []
    data_device_indices = []

    def fake_worker_plugins(**kwargs):
        plugin_device_indices.append(kwargs["device_index"])
        return []

    def fake_data(device_index):
        data_device_indices.append(device_index)
        return dict

    with (
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible_devices}),
        patch("dask_cuda.cuda_worker.initialize"),
        patch("dask_cuda.cuda_worker.Nanny") as mock_nanny,
        patch("dask_cuda.cuda_worker.worker_plugins", side_effect=fake_worker_plugins),
        patch("dask_cuda.cuda_worker.worker_data_function", return_value=fake_data),
    ):
        CUDAWorker("tcp://127.0.0.1:8786")

    assert mock_nanny.call_count == len(expected_indices)
    assert plugin_device_indices == expected_indices
    assert data_device_indices == expected_indices
