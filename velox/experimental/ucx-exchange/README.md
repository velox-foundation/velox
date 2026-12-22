# UCX Exchange

The UCX Exchange is a replacement for the inter-worker velox exchange that happens between tasks ending in a partitioned output operator and tasks having an exchange operator as source node. In Velox, this exchange is partially implemented; both the exchange server and the actual exchange source object implementations are outside the scope of Velox.

The velox UCX exchange implements all the necessary components to efficiently transfer cudf-vectors between tasks. At the core is a UCXX based transfer that directly copies the raw vector data from GPU memory to GPU memory.

## Prerequisites

The UCX exchange needs a system UCX built with CUDA support. On CentOS, `VELOX_ENABLE_CUDF=ON scripts/setup-centos-adapters.sh` installs UCX after CUDA, together with the other adapter dependencies. To install only CUDA and UCX, run `scripts/setup-centos-adapters.sh install_cuda install_ucx`.

## CMake Configuration

When building for the first time, this error occurs:

```
CMake Error at _build/release/_deps/geos-src/CMakeLists.txt:396 (add_custom_target):
  add_custom_target cannot create target "uninstall" because another target
  with the same name already exists.  The existing target is a custom target
  created in source directory
  "/gpfs/zc2/u/dnb/rapidsai-velox/_build/release/_deps/zstd-src/build/cmake/lib".
  See documentation for policy CMP0002 for more details.
```

Edit the file _build/release/_deps/geos-src/CMakeLists.txt, line 396 and change the target name from `uninstall` to `uninstall_geos`.

```
CUDA_ARCHITECTURES="80" EXTRA_CMAKE_FLAGS="-DVELOX_ENABLE_ARROW=ON -DVELOX_ENABLE_PARQUET=ON -DVELOX_ENABLE_BENCHMARKS=OFF -DVELOX_ENABLE_BENCHMARKS_BASIC=OFF" make cudf
```

In order to build the UCX exchange tests, add `-DVELOX_BUILD_TESTING=ON` to EXTRA_CMAKE_FLAGS above. To build only the exchange and exchange tests, run:
`cmake --build _build/release -j --target=ucx_exchange_test`.

Then for example to run tests:
`_build/release/velox/experimental/ucx-exchange/tests/ucx_exchange_test`


To build the UCXX tests:

```
cmake --build _build/release -j --target=exchange_client_tst
cmake --build _build/release -j --target=exchange_srv_tst

_build/release/velox/experimental/ucx-exchange/tests/exchange_srv_tst -logtostdout -v=3 -port <PORT>
_build/release/velox/experimental/ucx-exchange/tests/exchange_client_tst -logtostdout -v=3 -port <PORT>
```


```
To build the velox test:

cmake --build _build/release -j --target=1brc_server
cmake --build _build/release -j --target=1brc_client



CUDA_VISIBLE_DEVICES=4  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_server -inputfile /gpfs/zc2/zoltan/1brc/measurements.parquet  -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0 cudfChunkSizeGB=1

CUDA_VISIBLE_DEVICES=5 UCX_LOG_LEVEL=error UCX_TCP_KEEPINTVL=1ms UCX_KEEPALIVE_INTERVAL=1ms  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_client -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0

```

There's a common target called `exchange_tests` that builds all of the above:
```
cmake --build _build/release -j --target=exchange_tests
```

## Protocol

A channel links one destination of a producer task to one consumer. Its state lives on two workers:

- On the producer's worker, the task's `UcxOutputQueue` holds the state of each destination, and a `UcxExchangeServer` sends the destination's chunks.
- On the consumer's worker, the client's `UcxExchangeQueue` holds the state of each source, and a `UcxExchangeSource` receives the chunks.

The server and the source only drive UCX: they report what happened on the wire. The state on their side decides how the channel ends, with the tables in `UcxChannelState.cpp`, and the first decision wins.

### Messages

The consumer's worker gives each source a channel ID, `C` below, which the source sends in its handshake. A tag holds the channel ID in bits 63-32, the operation in bits 31-24 and the chunk's sequence number in bits 23-0. `UcxExchangeProtocol.h` defines each message.

```
 message             direction            sent as              body
 ──────────────────  ───────────────────  ───────────────────  ────────────────────────────
 handshake           consumer → producer  active message 124   version, C, destination,
                                                               worker ID, task ID
 handshake response  producer → consumer  tag C|0x04           status, intra-node flag,
                                                               version
 chunk metadata      producer → consumer  tag C|0x02|seq       kChunk: cuDF metadata, data
                                                               size, row count
 chunk data          producer → consumer  tag C|0x03|seq       the chunk's GPU buffer
 end message         producer → consumer  tag C|0x02|seq       kEnd: clean, or the
                                                               producer's error (≤ 4 KiB)
 close               consumer → producer  tag 0x05             kClose: task ID, destination
```

The sequence number counts a channel's chunks from 0, and the end message takes the number after the last chunk. The status of a handshake response is Accepted, VersionMismatch or MalformedHandshake. The close is the only control message so far. Control messages carry no channel ID: the Communicator of each worker posts one receive that matches the operation alone, and dispatches each message by its type. A version 0 consumer sends its handshake as active message 123, which the producer rejects (see "Protocol version").

### States

| Side | State | Meaning |
|---|---|---|
| producer's destination | Unpublished | A server waits, but the task has not announced the destination yet. |
| | Open | Chunks flow. |
| | Ended | The end, clean or the producer's error, is decided and queued. |
| | Released | Nothing more is sent, and the queued chunks are freed. |
| consumer's source | Registered | The client added the source. |
| | Open | The handshake response arrived and was accepted. |
| | Ended | The source ended: clean, with the producer's error, a transport error or a version mismatch. |
| | Released | The client closed. |

### Exchanges

`──►` is a message and `══►` is a chunk's data. The consumer is on the left, the producer on the right.

**A normal channel.** The response goes out as soon as the producer's worker creates the server, before the task may have announced the destination.

```
 consumer: source                                    producer: server and destination
 Registered
 handshake {version 1, C, destination, task} ───────► a server binds to the task's output
                                                     queue
              ◄─────── handshake response C|0x04 {Accepted, version 1}
 Registered → Open                                   Unpublished → Open once the task has
                                                     announced the destination
 ┌ for seq = 0, 1, … ────────────────────────────────────────────────────────────────┐
 │            ◄─────── chunk metadata C|0x02|seq {kChunk, data size, row count}      │
 │ allocate the data size                                                            │
 │            ◄═══════ chunk data C|0x03|seq                                         │
 └───────────────────────────────────────────────────────────────────────────────────┘
                                                     the server takes the end marker:
                                                     Open → Ended (clean)
              ◄─────── end message C|0x02|seq {kEnd, clean}
 Open → Ended (clean)                                the send completes: Ended → Released
```

**The producer fails.**

```
 … chunks as in a normal channel …
                                                     the task fails: Open → Ended (the
                                                     producer's error), queued chunks freed
              ◄─────── end message C|0x02|seq {kEnd, the producer's error}
 Open → Ended (producer error): the query fails      the send completes: Ended → Released
```

**The peers run different versions**, here a consumer of a later version. The producer creates no server. See "Protocol version" for the other combinations.

```
 handshake {version 2, C, …} ───────────────────────► a worker of version 1 reads only the
                                                     version and C
              ◄─────── handshake response C|0x04 {VersionMismatch, version 1}
 Registered → Ended (version mismatch): the query fails
```

**The consumer closes early**, as after a `LIMIT`. See "Closing a channel" for the details.

```
 the client closes: Open → Released
 close 0x05 {kClose, task, destination} ────────────► Open → Released: queued chunks freed,
                                                     nothing more sent
 the source drains, in sequence order:               the server lets the sends it posted
                                                     complete
              ◄─────── chunk metadata C|0x02|seq
 receive of 0 bytes on C|0x03|seq
              ◄═══════ chunk data: UCX truncates the receive and drops the data,
                       and the send completes and frees its GPU buffer
              ◄─────── end message C|0x02|seq {kEnd, clean}: acknowledges the close
 the drain ends                                      the server closes
```

The drain also ends when the endpoint closes, or `cudf.exchange_handshake_timeout_ms` after it started.

**The consumer closes during the handshake.** A source that has not sent its handshake yet sends only the close and does not drain.

```
 handshake {version 1, C, destination, task} ───────► can arrive before or after the close
 the client closes: Registered → Released
 close 0x05 {kClose, task, destination} ────────────► Released, whether a server exists
                                                     or not
              ◄─────── handshake response C|0x04      if the handshake arrived: a server is
                                                     created and answers
 the source drains as after an early close           the server sends the end message in its
                                                     first step
```

**The connection is lost.**

```
                    ✕ ✕ ✕   the endpoint closes   ✕ ✕ ✕
 Registered or Open → Ended (transport error):       → Released: the consumer is gone
 the query fails. A source that already ended
 keeps its outcome.
```

**The handshake arrives before the producer task exists.** The output queue manager on the producer's worker creates a Pending output queue for the unknown task. A close for an unknown task does the same, with its destination Released.

```
 handshake {version 1, C, destination, task} ───────► a server binds to a Pending output
                                                     queue: Unpublished
              ◄─────── handshake response C|0x04 {Accepted, version 1}
 Registered → Open                                   the task initializes and claims the
                                                     queue: Unpublished → Open
 … chunks as in a normal channel …
```

A Pending output queue that no server is bound to, and that has been idle for 60 s, is dropped by the next task initialization on that worker. A task that initializes after that gets a new output queue, without the Released destinations and the server failure that the dropped queue recorded.

**A channel within one worker**, with `cudf.intra_node_exchange` on. The producer's worker recognizes it by the worker ID in the handshake. It uses the UCX path when the task is not initialized yet or broadcasts its output.

```
 handshake, response and close: over UCX, as above; the response says that the channel is
 within one worker
 chunks and the end message: through IntraNodeTransferRegistry. The source takes the
 producer's GPU buffer, with no copy. The end carries the outcome.
 after a close: no end message; the source drains at most the handshake response
```

## Protocol version

The workers of a UCX exchange speak a versioned wire protocol. The handshake that a consumer sends carries the version, and the producer's response carries it back. `kProtocolVersion` in `UcxExchangeProtocol.h` is 1. Code before protocol version 1 sent no version and counts as version 0.

All workers of a cluster must run the same version. Peers of different versions do not exchange data and do not try to understand each other. During a rolling upgrade, every query that spans two versions fails gracefully, until all workers run the same one.

A mismatch fails the query with one of these errors:

- The consumer reports `UCX exchange peers must run the same protocol version: this worker runs <version>, producer worker <host>:<port> runs <version>`.
- The producer logs `UCX exchange peers must run the same protocol version: this worker runs <version>, consumer worker <ip> runs <version>`. With a consumer of another version from 1 on, it reads only the version and the channel ID at the start of the handshake, so it cannot name the task and leaves it running; the consumer's error fails the query. With a version 0 consumer, whose handshake it can read, it also fails its task with the error, if the task has initialized its output.

A version 0 peer knows no versions, so it cannot report a mismatch. Version 1 sends its handshake under a new active-message ID, which a version 0 worker does not know. With a version 0 producer and a version 1 consumer, the producer's worker drops the handshake and never answers. The consumer fails its query after `cudf.exchange_handshake_timeout_ms` (30 seconds by default) with `No handshake response from producer within <N> ms, host <host>:<port>, task <task>/<destination>: the producer may be unreachable, may have dropped the handshake, or may run an older UCX exchange protocol version`. The version 0 producer notices nothing: its task stays running until the coordinator aborts it. With a version 1 producer and a version 0 consumer, the handshake arrives under the old ID, whose handler only rejects: the producer sends its 16-byte response on the tag that version 0 expects. The consumer's 8-byte receive then fails with a message truncation error, which fails its query without the version text. The version 1 producer logs the version text, and fails its task with it only if the task is initialized on that worker.

A handshake of the producer's version whose size does not match that version is malformed, and so is one for a destination above 2147483647, the largest destination a producer has. The producer's worker rejects it at once from its version and channel ID, logs it and leaves the task running, since it cannot name the task reliably. The consumer reports `Producer rejected the handshake as malformed, host <host>:<port>, task <task>/<destination>: this worker sent a handshake of <size> bytes of protocol version <version>`. A handshake too short to hold the version and the channel ID is logged and dropped.

## Closing a channel

A consumer closes a channel early when it needs no more data, as after a `LIMIT`. Its source sends a close message to the producer's worker at once, also during the handshake. The close releases the producer's destination, so that the producer task can finish.

The producer acknowledges the close. Its server lets the sends it already posted complete, since UCX cannot cancel a send. It then sends an end message on the channel's next metadata tag, and closes. A handshake can arrive after the close. The producer's worker then creates a server and sends the handshake response right after. The server sends the end message in its first step.

After the close, the source drains the channel. It receives what the producer sent, in sequence order, and drops it. It drops a chunk's data with a receive of 0 bytes. UCX completes that receive without moving the data, with `UCS_ERR_MESSAGE_TRUNCATED`, and completes the producer's rendezvous send, which frees its GPU buffer. The drain ends when the end message arrives, the endpoint closes, or `cudf.exchange_handshake_timeout_ms` passes from the start of the drain. It also ends when the handshake cannot be sent, the producer rejects the handshake, or a message cannot be received or decoded. The source then cleans up. The consumer does not wait for the drain: its close returns at once.

A source closed before it sent its handshake sends only the close. A source that ended before its close does not drain. With `cudf.intra_node_exchange` on, a channel within one worker sends no end message after a close. Its source drains at most the handshake response: a source closed during the handshake ends its drain once the response says that the channel is within one worker.

## Code Formatting

We use the same code formating as velox.
The pre-commit hook needs to be activate once. Then formatting happens on every commit. These are the steps:

 -   Install the Python pre-commit package locally: pip install pre-commit
 -   Change to the velox directory where the velox repository is checked out, e.g. cd ~/velox
 -   Install the pre-commit hook in that directory: ~/.local/bin/pre-commit install
    Optionally, run the pre-commit hook "offline" to format some files, e.g.: ~/.local/bin/pre-commit run --files ./velox/experimental/ucx-exchange/*

When a file is ready to commit, the pre-commit hook runs and stops the commit whenever it has re-formatted the file, then the file can be re-viewed or directly added again and committed.
