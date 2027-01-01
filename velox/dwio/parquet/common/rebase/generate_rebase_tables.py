#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Generates compact RebaseDateTimeTables.cpp from Spark's JSON rebase tables.

Inputs:
  --gj-json  gregorian-julian-rebase-micros.json from Apache Spark.
  --jg-json  julian-gregorian-rebase-micros.json from Apache Spark.

Usage:
  python3 -I generate_rebase_tables.py \
      --gj-json gregorian-julian-rebase-micros.json \
      --jg-json julian-gregorian-rebase-micros.json \
      > ../RebaseDateTimeTables.cpp
"""

import argparse
import json

GREGORIAN_YEAR_ONE_SECONDS = -719162 * 86400
JULIAN_YEAR_ONE_SECONDS = -719164 * 86400
CUTOVER_SECONDS = -141427 * 86400
LAST_SWITCH_SECONDS = -2208988800

HEADER = """/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// GENERATED FILE, DO NOT EDIT. See rebase/generate_rebase_tables.py.
// Extracted from Apache Spark's gregorian-julian-rebase-micros.json and
// julian-gregorian-rebase-micros.json with the universal pre-1582 calendar
// switches factored out into closed-form day arithmetic.

#include "velox/dwio/parquet/common/RebaseDateTimeTables.h"

namespace facebook::velox::parquet::rebase_tables {

// clang-format off"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gj-json", required=True)
    parser.add_argument("--jg-json", required=True)
    args = parser.parse_args()

    with open(args.gj_json, encoding="utf-8") as gj_file:
        gj = {r["tz"]: (r["switches"], r["diffs"]) for r in json.load(gj_file)}
    with open(args.jg_json, encoding="utf-8") as jg_file:
        jg = {r["tz"]: (r["switches"], r["diffs"]) for r in json.load(jg_file)}
    assert sorted(gj.keys()) == sorted(jg.keys())

    # Reference UTC pre-1582 switches to verify every zone matches shifted UTC.
    utc_gsw, utc_gdf = gj["UTC"]
    utc_jsw, utc_jdf = jg["UTC"]

    post_pool = []
    post_index = {}
    zone_rows = []

    for zone in sorted(gj.keys()):
        gsw, gdf = gj[zone]
        jsw, jdf = jg[zone]
        time_offset = GREGORIAN_YEAR_ONE_SECONDS - gsw[0]
        cal_offset = JULIAN_YEAR_ONE_SECONDS - jsw[0]

        # Verify pre-1582 switches match UTC shifted by (time_offset, cal_offset).
        for idx in range(len(utc_gsw) - 1):
            assert gsw[idx] == utc_gsw[idx] - time_offset, (zone, idx)
            assert gdf[idx] == utc_gdf[idx] + (time_offset - cal_offset), (zone, idx)
        for idx in range(len(utc_jsw) - 1):
            assert jsw[idx] == utc_jsw[idx] - cal_offset, (zone, idx)
            assert jdf[idx] == utc_jdf[idx] + (cal_offset - time_offset), (zone, idx)

        g_post = tuple(
            (s, d)
            for s, d in zip(gsw, gdf)
            if CUTOVER_SECONDS - time_offset < s < LAST_SWITCH_SECONDS
        )
        j_post = tuple(
            (s, d)
            for s, d in zip(jsw, jdf)
            if CUTOVER_SECONDS - cal_offset < s < LAST_SWITCH_SECONDS
        )
        # Verify JG post-1582 switches are exact inverses of GJ.
        assert tuple((s + d, -d) for s, d in g_post) == j_post, zone

        if g_post not in post_index:
            post_index[g_post] = (len(post_pool), len(g_post))
            post_pool.extend(g_post)
        off, cnt = post_index[g_post]
        zone_rows.append((zone, time_offset, cal_offset, off, cnt))

    out = [HEADER]
    out.append("const Post1582Switch kPost1582Switches[] = {")
    for s, d in post_pool:
        out.append(f"    {{{s}LL, {d}}},")
    out.append("};\n")
    out.append(f"const size_t kPost1582SwitchCount = {len(post_pool)};\n")

    out.append("const ZoneRebaseEntry kZoneTable[] = {")
    for zone, t_off, c_off, off, cnt in zone_rows:
        out.append(f'    {{"{zone}", {t_off}, {c_off}, {off}, {cnt}}},')
    out.append("};\n")
    out.append(f"const size_t kZoneCount = {len(zone_rows)};")
    out.append("// clang-format on\n")
    out.append("} // namespace facebook::velox::parquet::rebase_tables")
    print("\n".join(out))


if __name__ == "__main__":
    main()
