====================
Conversion Functions
====================

.. flink:function:: cast(value AS type) -> type

    Explicitly casts a ``value`` to a specified ``type``.

.. flink:function:: try_cast(value AS type) -> type

    Returns the ``value`` cast to ``type`` if possible, or NULL if not
    possible. Casting a floating-point type or a decimal to an integral type
    never fails, so ``try_cast`` returns the same results as ``cast``.
    Casting a string can fail, as described below.

The examples below were verified on Apache Flink 2.3.0 in batch mode.

Cast to Integral Types
----------------------

Integral types include bigint, integer, smallint, and tinyint.

From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

Casting a real or double to an integral type cuts the fraction toward zero.
It never fails. NaN becomes 0 and a value outside the range of the result type
saturates to the minimum or maximum of integer or bigint. Tinyint and smallint
are narrowed from integer, so an out-of-range value wraps around.

Valid examples

::

  SELECT cast(2.5E0 as integer); -- 2
  SELECT cast(-2.5E0 as integer); -- -2
  SELECT cast(0.9E0 as bigint); -- 0
  SELECT cast(-0.5E0 as bigint); -- 0
  SELECT cast(12345.67E0 as bigint); -- 12345
  SELECT cast(cast(2.5 as real) as integer); -- 2
  SELECT cast(127.8E0 as tinyint); -- 127
  SELECT cast(300.5E0 as tinyint); -- 44
  SELECT cast(40000.5E0 as smallint); -- -25536
  SELECT cast(1E30 as integer); -- 2147483647
  SELECT cast(-1E30 as integer); -- -2147483648
  SELECT cast(1E30 as bigint); -- 9223372036854775807
  SELECT cast(-1E30 as bigint); -- -9223372036854775808
  SELECT cast(cast('Infinity' as double) as bigint); -- 9223372036854775807
  SELECT cast(cast('Infinity' as double) as tinyint); -- -1
  SELECT cast(cast('-Infinity' as double) as smallint); -- 0
  SELECT cast(cast('NaN' as double) as bigint); -- 0
  SELECT cast(cast('NaN' as double) as tinyint); -- 0
  SELECT cast(cast(2147483648.0 as real) as bigint); -- 2147483648
  SELECT cast(cast(3.4E38 as real) as integer); -- 2147483647

From decimal
^^^^^^^^^^^^

Casting a decimal to an integral type cuts the fraction toward zero. It never
fails. A value outside the range of the result type wraps around.

Valid examples

::

  SELECT cast(cast(2.5 as decimal(10, 1)) as integer); -- 2
  SELECT cast(cast(-2.5 as decimal(10, 1)) as integer); -- -2
  SELECT cast(cast(0.9 as decimal(10, 1)) as bigint); -- 0
  SELECT cast(cast(-0.5 as decimal(10, 1)) as bigint); -- 0
  SELECT cast(cast(300.5 as decimal(20, 1)) as tinyint); -- 44
  SELECT cast(cast(40000.5 as decimal(20, 1)) as smallint); -- -25536
  SELECT cast(cast(12345678901.5 as decimal(20, 1)) as integer); -- -539222987
  SELECT cast(cast(-12345678901.5 as decimal(20, 1)) as integer); -- 539222987
  SELECT cast(cast(12345678901.5 as decimal(20, 1)) as bigint); -- 12345678901

From strings
^^^^^^^^^^^^

Casting a varchar to an integral type reads the string as a decimal number and
cuts the fraction toward zero. A leading sign is allowed, and either side of
the decimal point may be empty. Only the space character is trimmed from both
ends of the string. A tab, a newline or any other whitespace is an error. A
string that is not a plain decimal number, such as ``1e3``, ``0x10`` or an
empty string, is an error, and so is a value whose integer part is outside the
range of the result type. ``cast`` fails on an error and ``try_cast`` returns
NULL.

Valid examples

::

  SELECT cast('0.5' as integer); -- 0
  SELECT cast('-0.5' as bigint); -- 0
  SELECT cast('2.5' as integer); -- 2
  SELECT cast('-2.5' as integer); -- -2
  SELECT cast('.5' as integer); -- 0
  SELECT cast('5.' as integer); -- 5
  SELECT cast('.' as integer); -- 0
  SELECT cast('+5' as integer); -- 5
  SELECT cast('007' as integer); -- 7
  SELECT cast(' 12 ' as integer); -- 12
  SELECT cast('-128' as tinyint); -- -128
  SELECT cast('12345678901.5' as bigint); -- 12345678901

Invalid examples

::

  SELECT cast('\t12' as integer); -- Error
  SELECT cast('300' as tinyint); -- Error
  SELECT cast('300.5' as tinyint); -- Error
  SELECT cast('1e3' as integer); -- Error
  SELECT cast('0x10' as integer); -- Error
  SELECT cast('1.2.3' as integer); -- Error
  SELECT cast('' as integer); -- Error
  SELECT try_cast('1e3' as integer); -- NULL
