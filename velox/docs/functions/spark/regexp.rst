============================
Regular Expression Functions
============================

Regular expression functions use RE2 as the regex engine. RE2 is fast, but
supports only a subset of PCRE syntax and in particular does not support
backtracking and associated features (e.g. back references).
Java and RE2 regex output can diverge and users should be cautious that
the patterns they are using perform similarly between RE2 and Java.
For example, character class unions, intersections, and differences
``([a[b]], [a&&[b]], [a&&[^b]])`` are interpreted as a single character class
that contain ``[, &, and ^`` rather than union, intersection, or
difference of the character classes.


See https://github.com/google/re2/wiki/Syntax for more information.

.. spark:function:: like(string, pattern) -> boolean
                     like(string, pattern, escape) -> boolean

    Evaluates if the ``string`` matches the ``pattern``. Patterns can contain
    regular characters as well as wildcards. Wildcard characters can be escaped
    using the single character specified for the ``escape`` parameter. Only ASCII
    characters are supported for the ``escape`` parameter. Matching is case sensitive.

    Note: The wildcard '%' represents 0, 1 or multiple characters and the
    wildcard '_' represents exactly one character.

    Note: Each function instance allow for a maximum of ``expression.max_compiled_regexes``
    (default 100) regular expressions to be compiled per thread of execution. Not all patterns
    require compilation of regular expressions. Patterns 'hello', 'hello%', '_hello__%',
    '%hello', '%__hello_', '%hello%', where 'hello', 'velox'
    contains only regular characters and '_' wildcards are evaluated without
    using regular expressions. Only those patterns that require the compilation of
    regular expressions are counted towards the limit. ::

        SELECT like('abc', '%b%'); -- true
        SELECT like('a_c', '%#_%', '#'); -- true

.. spark:function:: regexp(string, pattern) -> boolean

    This is an alias for :spark:func:`rlike`.

.. spark:function:: regexp_extract(string, pattern) -> varchar

    Returns the first substring matched by the regular expression ``pattern``
    in ``string``.

    regexp_extract does not support column references for the ``pattern`` argument.
    Patterns must be constant values. ::

        SELECT regexp_extract('1a 2b 14m', '\d+'); -- 1

.. spark:function:: regexp_extract(string, pattern, group) -> varchar
    :noindex:

    Finds the first occurrence of the regular expression ``pattern`` in
    ``string`` and returns the capturing group number ``group``.

    regexp_extract does not support column references for the ``pattern`` argument.
    Patterns must be constant values. ::

        SELECT regexp_extract('1a 2b 14m', '(\d+)([a-z]+)', 2); -- 'a'

.. spark:function:: regexp_extract_all(string, pattern) -> array(varchar):

    Returns the substring(s) matched by the regular expression ``pattern``
    in ``string``::

        SELECT regexp_extract_all('1a 2b 14m', '\d+'); -- [1, 2, 14]

.. spark:function:: regexp_extract_all(string, pattern, group) -> array(varchar):
    :noindex:

    Finds all occurrences of the regular expression ``pattern`` in
    ``string`` and returns the capturing group number ``group``::

        SELECT regexp_extract_all('1a 2b 14m', '(\d+)([a-z]+)', 2); -- ['a', 'b', 'm']

    For both signatures, after an empty match the search resumes at the next
    character, i.e. UTF-8 code point, as in Spark::

        SELECT regexp_extract_all('ΟΣ', 'x*', 0); -- ['', '', '']

    Unlike Spark, the search does not resume between the two UTF-16 code units
    of a character outside the Basic Multilingual Plane, such as an emoji, so
    an empty match there is not returned::

        SELECT regexp_extract_all('😀', 'x*', 0); -- ['', ''] (Spark returns ['', '', ''])

.. spark:function:: regexp_instr(string, pattern) -> integer

    Returns the 1-based character position of the first substring in ``string``
    that matches the regular expression ``pattern``. Returns 0 if no match is found.
    If ``string`` is NULL, returns NULL.

    Examples:

    ::

        SELECT regexp_instr('hello world', 'world'); -- 7
        SELECT regexp_instr('abc123def', '[0-9]+'); -- 4
        SELECT regexp_instr('hello', 'xyz'); -- 0

.. spark:function:: regexp_like(string, pattern) -> boolean

    This is an alias for :spark:func:`rlike`.

.. spark:function:: rlike(string, pattern) -> boolean

    Evaluates the regular expression ``pattern`` and determines if it is
    contained within ``string``.

    This function is similar to the ``LIKE`` operator, except that the
    pattern only needs to be contained within ``string``, rather than
    needing to match all of ``string``. In other words, this performs a
    *contains* operation rather than a *match* operation. You can match
    the entire string by anchoring the pattern using ``^`` and ``$``.

    rlike does not support column references for the ``pattern`` argument.
    Patterns must be constant values. ::

        SELECT rlike('1a 2b 14m', '\d+b'); -- true

.. spark:function:: regexp_replace(string, pattern, overwrite) -> varchar

    Replaces all substrings in ``string`` that match the regular expression ``pattern`` with the string ``overwrite``. If no match is found, the original string is returned as is. An ``overwrite`` that refers to a named group that does not exist, such as ``${missing}``, throws an exception even if ``pattern`` does not match. Spark returns the original ``string`` if ``pattern`` does not match. See `Spark's regexp_replace documentation <https://spark.apache.org/docs/latest/api/sql/index.html#regexp_replace>`_ for the canonical function behavior.
    A constant ``pattern`` is compiled once. Each function instance allows a maximum of ``expression.max_compiled_regexes`` (default 100) distinct ``pattern`` values that are not constant to be compiled per thread of execution. If this limit is exceeded the function will throw an exception. Capturing groups can be referenced in ``overwrite`` using ``$g`` for a numbered group or ``${name}`` for a named group. A
    dollar sign (``$``) may be included in the replacement by escaping it with a backslash (``\$``). If a backslash(``\``) is followed by any character other than a digit or another backslash(``\``) in the replacement, the preceding
    backslash(``\``) will be ignored.

    Parameters:

    - **string**: The string to be searched.
    - **pattern**: The regular expression pattern that is searched for in the string.
    - **overwrite**: The string that replaces the substrings in ``string`` that match the ``pattern``.

    Examples:

    ::

        SELECT regexp_replace('Hello, World!', 'l', 'L'); -- 'HeLLo, WorLd!'
        SELECT regexp_replace('300-300', '(\\d+)-(\\d+)', '400'); -- '400'
        SELECT regexp_replace('300-300', '(\\d+)', '400'); -- '400-400'
        SELECT regexp_replace('[{}]', '\}\]', '\}'); -- '[{}'

.. spark:function:: regexp_replace(string, pattern, overwrite, position) -> varchar
    :noindex:

    Replaces all substrings in ``string`` that match the regular expression ``pattern`` with the string ``overwrite`` starting from the specified ``position``.  If no match is found, the original string is returned as is. If the ``position`` is less than one, the function throws an exception. If ``position`` is greater than the length of ``string``, the function returns the original ``string`` without any modifications, except that an empty ``string`` is still searched at position 1. An ``overwrite`` that refers to a named group that does not exist, such as ``${missing}``, throws an exception for each row that is searched, even if ``pattern`` does not match. Spark returns the original ``string`` if ``pattern`` does not match. For a row that is not searched because of its ``position``, such an ``overwrite`` does not throw.
    A constant ``pattern`` is compiled once. Each function instance allows a maximum of ``expression.max_compiled_regexes`` (default 100) distinct ``pattern`` values that are not constant to be compiled per thread of execution. If this limit is exceeded the function will throw an exception. The ``pattern`` is checked even if ``position`` is greater than the length of ``string``. For such a row, an invalid ``pattern`` throws an exception, as in Spark, and a new ``pattern`` that is not constant is compiled and counts toward this limit. A ``pattern`` that Java accepts but RE2 rejects, such as ``(?=b)``, also throws an exception for such a row, while Spark returns the original ``string``. Capturing groups can be referenced in ``overwrite`` using ``$g`` for a numbered group or ``${name}`` for a named group. A
    dollar sign (``$``) may be included in the replacement by escaping it with a backslash (``\$``). If a backslash(``\``) is followed by any character other than a digit or another backslash(``\``) in the replacement, the preceding
    backslash(``\``) will be ignored.

    This function is 1-indexed, meaning the position of the first character is 1.
    Parameters:

    - **string**: The string to be searched.
    - **pattern**: The regular expression pattern that is searched for in the string.
    - **overwrite**: The string that replaces the substrings in ``string`` that match the ``pattern``.
    - **position**: The position to start from in terms of number of characters. 1 means to start from the beginning of the string. 3 means to start from the 3rd character. Positions less than one, the function will throw an error. If ``position`` is greater than the length of ``string``, the function returns the original ``string`` without any modifications. An empty ``string`` is still searched at position 1. Each code point counts as one character. Spark decodes ``string`` as Java does, so each ill-formed UTF-8 subsequence also counts as one character. This matches Spark 4.0.5, 4.1.4, 4.2.1, 4.3.0 and later. Spark 3.5, 4.0.0 to 4.0.4, 4.1.0 to 4.1.3 and 4.2.0 count UTF-16 code units instead, so they count a character outside the Basic Multilingual Plane, such as an emoji, as two positions. Velox keeps the bytes of ill-formed subsequences in the result. Spark 4.3.0 and earlier versions can replace them with U+FFFD.

    Examples:

    ::

        SELECT regexp_replace('Hello, World!', 'l', 'L', 6); -- 'Hello, WorLd!'

        SELECT regexp_replace('Hello, World!', 'l', 'L', 5); -- 'Hello, WorLd!'

        SELECT regexp_replace('Hello, World!', 'l', 'L', 100); -- 'Hello, World!'

        SELECT regexp_replace('abc', '', 'X', 3); -- 'abXcX'

        SELECT regexp_replace('abc', '', 'X', 4); -- 'abc'

        SELECT regexp_replace('', '', 'X', 1); -- 'X'

        SELECT regexp_replace('😀ab', 'a', 'X', 2); -- '😀Xb'

        SELECT regexp_replace('😀ab', 'a', 'X', 3); -- '😀ab' (Spark 3.5 returns '😀Xb')
