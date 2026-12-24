==================
Spark Query Runner
==================

Introduction
------------

The Spark Query Runner is a tool designed to facilitate the testing of Velox.
It helps ensure the correctness of Velox's computing against Spark and
provides a method for identifying potential issues in Velox's implementation.
Spark Query Runner is designed to run against Spark-4.3.0.

How It Works
------------

The Spark Query Runner operates by executing given SQL queries on Spark and
returning results as Velox data format, which allows the comparison of results
between Velox and Spark.

Since Spark 3.4, Spark Connect has introduced a decoupled client-server architecture
for Spark that allows remote connectivity to Spark clusters. From the client
perspective, Spark Connect mostly behaves as any other gRPC client, which is polyglot
and cross-platforms. During execution, the Spark Connect endpoint embedded on the
Spark Server receives and parses queries into Spark’s logical plan operators.
From there, the standard Spark execution process kicks in, ensuring that Spark
Connect leverages all of Spark’s optimizations and enhancements. Results are
streamed back to the client through gRPC as Arrow-encoded row batches.

In the Spark Query Runner, we use Spark Connect to submit queries to Spark and fetch
the results back to Velox. The steps for this process are as follows:

1. Provide the Spark SQL query to be executed. The query could be generated from Velox
   plan node or manually written.
2. Set ANSI mode and the session timezone in the Spark session through gRPC API `Config`.
   They are taken from the Velox query configs ``spark.ansi_enabled`` and
   ``session_timezone`` (UTC if not set, as in Velox), so that Spark runs the query
   with the same settings as Velox.
3. Create a protobuf message `ExecutePlanRequest` from the SQL query. The protocols
   used by Spark Connect are defined in `Apache Spark <https://github.com/apache/spark/tree/v4.3.0/sql/connect/common/src/main/protobuf/spark/connect>`_.
4. Submit the message to SparkConnectService through gRPC API `ExecutePlan`.
5. Fetch Spark's results from execution response. Results are in Arrow IPC stream format,
   and can be read as Arrow RecordBatch by `arrow::ipc::RecordBatchReader`.
6. Convert Arrow RecordBatch as Velox vector for the comparison with Velox's results.

Usage
-----

To use the Spark Query Runner, you will need to deploy an executable Spark and start the
Spark Connect server with below command. Since Spark 4.0, the Spark Connect server is
bundled in the Spark distribution, so no extra jar is needed.

.. code-block::

    "$SPARK_HOME"/sbin/start-connect-server.sh

Spark should be configured with the settings in
``scripts/ci/spark/conf/spark-defaults.conf.example``. ANSI mode and the session
timezone need not be configured, as the Spark Query Runner sets them before each query.
If Spark Connect server is started successfully, you can see log as below. The server
will be started at `localhost:15002`.

.. code-block::

    INFO SparkConnectServer: Spark Connect server started at: 0:0:0:0:0:0:0:0%0:15002

Another option is to use Spark Query Runner in the docker image `ghcr.io/facebookincubator/velox-dev:spark-server`
provided by Velox. It includes an executable Spark and the start script. You can download
the image and run below command to start Spark connect server in it.

.. code-block::

    bash /opt/start-spark.sh

You can then provide the Spark Query Runner with the SQL query and the data to run the
query on. The tool will execute the query on Spark and return results as Velox data format.

Currently to use Spark as reference DB is only supported in aggregate fuzzer test, in which
the results from Velox and Spark are compared to check for any differences. If the results
match, it indicates that Velox is producing the correct output. If the results differ, it
suggests a potential issue in Velox that needs to be investigated. You can trigger its test
referring to :doc:`Fuzzer <fuzzer>`.

SQL Generation
--------------

The Spark Query Runner converts Velox plans that consist of Values, Project,
single-step Aggregation and Window nodes to Spark SQL. Expressions are translated
to the Spark SQL equivalents, e.g. ``add(a, b)`` becomes ``(a + b)``,
``like(s, p, e)`` becomes ``(s LIKE p ESCAPE e)`` and ``first_ignore_null(x)``
becomes ``first(x, true)``. ``like(s, p)`` has no escape character, so the
backslashes in ``p`` are doubled for Spark SQL, which escapes with a backslash by
default. Constants become literals of the same type, e.g. ``CAST(-5 AS INT)`` and
``timestamp_micros(1000L)``. Other functions are called by their names. Plans,
expressions, types and values that cannot be expressed in Spark SQL with the same
semantics, e.g. nondeterministic functions, partial aggregations, sorted
aggregations, RANGE frames with offsets, intervals day to second, HUGEINT and
timestamps with nanoseconds, are reported as not supported by the reference DB.
``isConstantExprSupported`` returns false for such constants, so the expression
fuzzer generates them as columns.

The input data is written to Parquet files, which Spark reads as temporary views.
Spark cannot read struct fields with empty or case-insensitively duplicate names,
so the fields of such structs are named ``col1``, ``col2``, etc. in the files and
in the generated SQL. ``to_json`` of such structs is reported as not supported,
because Spark would write the new names as JSON keys. Year-month intervals are
written as the number of months and converted back by ``make_ym_interval``.

Error Handling
--------------

The input of a query is written to Parquet files, which Spark reads through temporary
views. Spark errors from creating these views and from running the query are classified
by the Java exception class, the error condition and the SQLSTATE that Spark Connect
reports for them, and handled as follows.

* Not supported by the reference DB, so the results are not verified: analysis errors
  (``AnalysisException``, including legacy errors that have no SQLSTATE, and SQLSTATE
  class 42), unsupported features (class 0A), resource limit errors (classes 53 and
  54), Spark internal errors (class XX) and fatal JVM errors, e.g.
  ``OutOfMemoryError``. These errors mean that Spark cannot run the query.
* Reported as a reference query failure: the other errors, e.g. division by zero with
  ANSI mode enabled. So are the errors with SQLSTATE 42K0B that Spark raises for
  datetime patterns and strings while evaluating expressions, e.g.
  ``INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION`` for the
  week-based pattern ``YYYY``, and the analysis errors
  ``INVALID_FORMAT.ESC_IN_THE_MIDDLE`` and ``INVALID_FORMAT.ESC_AT_THE_END`` that Spark
  raises for invalid escapes in LIKE patterns while evaluating expressions.
* Fails the test: a parse error, which means that the SQL generated from the Velox plan
  is invalid, and the errors that make every query fail: Spark cannot find the input
  files (``PATH_NOT_FOUND``), e.g. because it runs on another host than the Spark Query
  Runner, and the SparkContext is stopped or shut down.

These cases are reported as not supported as well:

* The Velox plan cannot be converted to Spark SQL.
* The input cannot be written to Parquet, e.g. timestamps out of the microsecond range.
* The results have a type that cannot be converted from Arrow, e.g. day-time intervals.
* The query runs longer than the timeout and is interrupted. The aggregation fuzzer sets
  the timeout with ``--req_timeout_ms``, which is 5 minutes by default. The Spark Query
  Runner then checks that Spark can still run a query that needs an executor.
* gRPC reports ``RESOURCE_EXHAUSTED``, e.g. for a result batch larger than the 128 MiB
  message size limit.

The test fails if the Spark session configs cannot be set, gRPC reports an error other
than a Spark error, a timeout or ``RESOURCE_EXHAUSTED``, e.g. because the Spark Connect
server cannot be reached or rejects the requests, or a query that runs longer than the
timeout cannot be interrupted. Spark Connect reports Spark errors with the gRPC status
``INTERNAL``, and fatal JVM errors with ``UNKNOWN``. The test also fails if Spark cannot
run a query after the interrupt within the timeout, e.g. because the tasks of the
interrupted query ignore the interrupt and keep the executors busy, which would make the
following queries time out too.

Unsupported and failed queries are logged with the ``Spark query`` prefix, and plans
that cannot be converted to Spark SQL are logged with the plan.

In local mode, a task that runs out of memory kills the whole Spark Connect server.
Running Spark in local-cluster mode, e.g. with ``spark.master local-cluster[1,4,3072]``
and ``spark.executor.memory 2g``, runs the tasks in a separate executor JVM, which is
relaunched after such a failure. In local-cluster mode,
``spark.task.reaper.enabled true`` and ``spark.task.reaper.killTimeout``, e.g. ``60s``,
also make the executor JVM exit, and be relaunched, if a task of an interrupted query
does not stop within the kill timeout. Use a query timeout longer than the kill timeout
so that Spark can run queries again before the check after the interrupt times out.
