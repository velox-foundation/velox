***********************
Spark Functions
***********************

The semantics of Spark functions align with
`Spark 4.3 <https://spark.apache.org/docs/4.3.0/api/sql/>`_.
In the function descriptions, a function is marked as *ANSI compliant*
if it adheres to ANSI standard, subject to the :doc:`spark.ansi_enabled <configs>`
configuration. Otherwise, it simply follows Spark's semantics in ANSI OFF mode.

Some functions report errors with the error code ``SPARK:<condition>``, where
``<condition>`` is the error condition Spark raises for the same error, as named
in `error-conditions.json <https://github.com/apache/spark/blob/master/common/utils/src/main/resources/error/error-conditions.json>`_.
The description of each function lists the codes it reports.

.. toctree::
    :maxdepth: 1

    functions/spark/math
    functions/spark/bitwise
    functions/spark/decimal
    functions/spark/comparison
    functions/spark/string
    functions/spark/datetime
    functions/spark/array
    functions/spark/map
    functions/spark/misc
    functions/spark/regexp
    functions/spark/binary
    functions/spark/aggregate
    functions/spark/window
    functions/spark/conversion
    functions/spark/url
    functions/spark/json

Here is a list of all scalar and aggregate Spark functions available in Velox.
Function names link to function descriptions. Check out coverage maps
for :doc:`all <functions/spark/coverage>` functions.

.. raw:: html

    <style>

    table.rows th {
        background-color: lightblue;
        border-style: solid solid solid solid;
        border-width: 1px 1px 1px 1px;
        border-color: #AAAAAA;
        text-align: center;
    }

    table.rows td {
        border-style: solid solid solid solid;
        border-width: 1px 1px 1px 1px;
        border-color: #AAAAAA;
    }

    table.rows tr {
        border-style: solid solid solid solid;
        border-width: 0px 0px 0px 0px;
        border-color: #AAAAAA;
    }

    table.rows td:nth-child(4) {
        background-color: lightblue;
    }
    </style>

.. table::
    :widths: auto
    :class: rows

    ==================================================  ==================================================  ==================================================  ==  ==================================================  ==  ==================================================
    Scalar Functions                                                                                                                                                Aggregate Functions                                     Window Functions
    ==========================================================================================================================================================  ==  ==================================================  ==  ==================================================
    :spark:func:`abs`                                   :spark:func:`elt`                                   :spark:func:`randn`                                     :spark:func:`approx_percentile`                         :spark:func:`dense_rank`
    :spark:func:`acos`                                  :spark:func:`empty2null`                            :spark:func:`random`                                    :spark:func:`avg`                                       :spark:func:`nth_value`
    :spark:func:`acosh`                                 :spark:func:`encode`                                :spark:func:`randstr`                                   :spark:func:`bit_and`                                   :spark:func:`ntile`
    :spark:func:`add`                                   :spark:func:`endswith`                              :spark:func:`read_side_padding`                         :spark:func:`bit_or`                                    :spark:func:`rank`
    :spark:func:`add_deny_precision_loss`               :spark:func:`equalnullsafe`                         :spark:func:`regexp_extract`                            :spark:func:`bit_xor`                                   :spark:func:`row_number`
    :spark:func:`add_months`                            :spark:func:`equalto`                               :spark:func:`regexp_extract_all`                        :spark:func:`bitmap_construct_agg`
    :spark:func:`aggregate`                             :spark:func:`exists`                                :spark:func:`regexp_instr`                              :spark:func:`bitmap_or_agg`
    :spark:func:`array`                                 :spark:func:`exp`                                   :spark:func:`regexp_replace`                            :spark:func:`bloom_filter_agg`
    :spark:func:`array_append`                          :spark:func:`expm1`                                 :spark:func:`remainder`                                 :spark:func:`collect_list`
    :spark:func:`array_compact`                         :spark:func:`factorial`                             :spark:func:`repeat`                                    :spark:func:`collect_set`
    :spark:func:`array_contains`                        :spark:func:`filter`                                :spark:func:`replace`                                   :spark:func:`corr`
    :spark:func:`array_distinct`                        :spark:func:`find_in_set`                           :spark:func:`reverse`                                   :spark:func:`covar_samp`
    :spark:func:`array_except`                          :spark:func:`flatten`                               :spark:func:`right`                                     :spark:func:`first`
    :spark:func:`array_insert`                          :spark:func:`floor`                                 :spark:func:`rint`                                      :spark:func:`first_ignore_null`
    :spark:func:`array_intersect`                       :spark:func:`forall`                                :spark:func:`rlike`                                     :spark:func:`kurtosis`
    :spark:func:`array_join`                            :spark:func:`format_number`                         :spark:func:`round`                                     :spark:func:`last`
    :spark:func:`array_max`                             :spark:func:`from_unixtime`                         :spark:func:`rpad`                                      :spark:func:`last_ignore_null`
    :spark:func:`array_min`                             :spark:func:`from_utc_timestamp`                    :spark:func:`rtrim`                                     :spark:func:`max`
    :spark:func:`array_position`                        :spark:func:`get`                                   :spark:func:`sec`                                       :spark:func:`max_by`
    :spark:func:`array_prepend`                         :spark:func:`get_json_object`                       :spark:func:`second`                                    :spark:func:`min`
    :spark:func:`array_remove`                          :spark:func:`get_timestamp`                         :spark:func:`sequence`                                  :spark:func:`min_by`
    :spark:func:`array_repeat`                          :spark:func:`greaterthan`                           :spark:func:`sha1`                                      :spark:func:`mode`
    :spark:func:`array_sort`                            :spark:func:`greaterthanorequal`                    :spark:func:`sha2`                                      :spark:func:`regr_replacement`
    :spark:func:`array_sort_desc`                       :spark:func:`greatest`                              :spark:func:`shiftleft`                                 :spark:func:`skewness`
    :spark:func:`array_union`                           :spark:func:`hash`                                  :spark:func:`shiftright`                                :spark:func:`stddev`
    :spark:func:`arrays_overlap`                        :spark:func:`hash_with_seed`                        :spark:func:`shiftrightunsigned`                        :spark:func:`stddev_samp`
    :spark:func:`arrays_zip`                            :spark:func:`hex`                                   :spark:func:`shuffle`                                   :spark:func:`sum`
    :spark:func:`ascii`                                 :spark:func:`hour`                                  :spark:func:`sign`                                      :spark:func:`var_samp`
    :spark:func:`asin`                                  :spark:func:`hypot`                                 :spark:func:`sin`                                       :spark:func:`variance`
    :spark:func:`asinh`                                 :spark:func:`initcap`                               :spark:func:`sinh`
    :spark:func:`assert_not_null`                       :spark:func:`instr`                                 :spark:func:`size`
    :spark:func:`atan`                                  :spark:func:`isnan`                                 :spark:func:`slice`
    :spark:func:`atan2`                                 :spark:func:`isnotnull`                             :spark:func:`sort_array`
    :spark:func:`atanh`                                 :spark:func:`isnull`                                :spark:func:`soundex`
    :spark:func:`base64`                                :spark:func:`json_array_length`                     :spark:func:`spark_partition_id`
    :spark:func:`between`                               :spark:func:`json_object_keys`                      :spark:func:`split`
    :spark:func:`bin`                                   :spark:func:`last_day`                              :spark:func:`sqrt`
    :spark:func:`bit_count`                             :spark:func:`least`                                 :spark:func:`startswith`
    :spark:func:`bit_get`                               :spark:func:`left`                                  :spark:func:`str_to_map`
    :spark:func:`bit_length`                            :spark:func:`length`                                :spark:func:`substring`
    :spark:func:`bitwise_and`                           :spark:func:`lessthan`                              :spark:func:`substring_index`
    :spark:func:`bitwise_not`                           :spark:func:`lessthanorequal`                       :spark:func:`subtract`
    :spark:func:`bitwise_or`                            :spark:func:`levenshtein`                           :spark:func:`subtract_deny_precision_loss`
    :spark:func:`bitwise_xor`                           :spark:func:`like`                                  :spark:func:`tan`
    :spark:func:`btrim`                                 :spark:func:`ln`                                    :spark:func:`tanh`
    :spark:func:`cbrt`                                  :spark:func:`locate`                                :spark:func:`timestamp_micros`
    :spark:func:`ceil`                                  :spark:func:`log`                                   :spark:func:`timestamp_millis`
    :spark:func:`char_type_write_side_check`            :spark:func:`log10`                                 :spark:func:`timestamp_seconds`
    :spark:func:`checked_add`                           :spark:func:`log1p`                                 :spark:func:`timestampadd`
    :spark:func:`checked_add_deny_precision_loss`       :spark:func:`log2`                                  :spark:func:`timestampdiff`
    :spark:func:`checked_div`                           :spark:func:`lower`                                 :spark:func:`to_json`
    :spark:func:`checked_divide`                        :spark:func:`lpad`                                  :spark:func:`to_pretty_string`
    :spark:func:`checked_multiply`                      :spark:func:`ltrim`                                 :spark:func:`to_unix_timestamp`
    :spark:func:`checked_multiply_deny_precision_loss`  :spark:func:`luhn_check`                            :spark:func:`to_utc_timestamp`
    :spark:func:`checked_subtract`                      :spark:func:`make_date`                             :spark:func:`transform`
    :spark:func:`checked_subtract_deny_precision_loss`  :spark:func:`make_timestamp`                        :spark:func:`transform_keys`
    :spark:func:`chr`                                   :spark:func:`make_timestamp_ntz`                    :spark:func:`transform_values`
    :spark:func:`concat`                                :spark:func:`make_ym_interval`                      :spark:func:`translate`
    :spark:func:`contains`                              :spark:func:`map`                                   :spark:func:`trim`
    :spark:func:`conv`                                  :spark:func:`map_concat`                            :spark:func:`trunc`
    :spark:func:`convert_timezone`                      :spark:func:`map_entries`                           :spark:func:`try_add`
    :spark:func:`cos`                                   :spark:func:`map_filter`                            :spark:func:`try_make_timestamp`
    :spark:func:`cosh`                                  :spark:func:`map_from_arrays`                       :spark:func:`try_make_timestamp_ntz`
    :spark:func:`cot`                                   :spark:func:`map_from_entries`                      :spark:func:`try_multiply`
    :spark:func:`crc32`                                 :spark:func:`map_keys`                              :spark:func:`try_subtract`
    :spark:func:`csc`                                   :spark:func:`map_sort`                              :spark:func:`unaryminus`
    :spark:func:`date_add`                              :spark:func:`map_values`                            :spark:func:`unbase64`
    :spark:func:`date_format`                           :spark:func:`map_zip_with`                          :spark:func:`unhex`
    :spark:func:`date_from_unix_date`                   :spark:func:`mask`                                  :spark:func:`unix_date`
    :spark:func:`date_sub`                              :spark:func:`md5`                                   :spark:func:`unix_micros`
    :spark:func:`date_trunc`                            :spark:func:`might_contain`                         :spark:func:`unix_millis`
    :spark:func:`datediff`                              :spark:func:`minute`                                :spark:func:`unix_seconds`
    :spark:func:`day`                                   :spark:func:`monotonically_increasing_id`           :spark:func:`unix_timestamp`
    :spark:func:`dayname`                               :spark:func:`month`                                 :spark:func:`unscaled_value`
    :spark:func:`dayofmonth`                            :spark:func:`monthname`                             :spark:func:`upper`
    :spark:func:`dayofweek`                             :spark:func:`months_between`                        :spark:func:`url_decode`
    :spark:func:`dayofyear`                             :spark:func:`multiply`                              :spark:func:`url_encode`
    :spark:func:`decimal_equalto`                       :spark:func:`multiply_deny_precision_loss`          :spark:func:`uuid`
    :spark:func:`decimal_greaterthan`                   :spark:func:`next_day`                              :spark:func:`varchar_type_write_side_check`
    :spark:func:`decimal_greaterthanorequal`            :spark:func:`normalize_nan_and_zero`                :spark:func:`week_of_year`
    :spark:func:`decimal_lessthan`                      :spark:func:`octet_length`                          :spark:func:`weekday`
    :spark:func:`decimal_lessthanorequal`               :spark:func:`overlay`                               :spark:func:`width_bucket`
    :spark:func:`decimal_notequalto`                    :spark:func:`pmod`                                  :spark:func:`xxhash64`
    :spark:func:`degrees`                               :spark:func:`power`                                 :spark:func:`xxhash64_with_seed`
    :spark:func:`div`                                   :spark:func:`quarter`                               :spark:func:`year`
    :spark:func:`divide`                                :spark:func:`radians`                               :spark:func:`year_of_week`
    :spark:func:`divide_deny_precision_loss`            :spark:func:`raise_error`                           :spark:func:`zip_with`
    :spark:func:`element_at`                            :spark:func:`rand`
    ==================================================  ==================================================  ==================================================  ==  ==================================================  ==  ==================================================
