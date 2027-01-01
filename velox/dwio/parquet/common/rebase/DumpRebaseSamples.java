/*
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

import java.time.LocalDateTime;
import java.time.ZoneId;
import java.util.Random;
import org.apache.spark.sql.catalyst.util.RebaseDateTime$;

/**
 * Prints the golden samples of RebaseDateTimeTest.cpp, computed by Spark's RebaseDateTime:
 * {zone, micros, gregorianToJulian, julianToGregorian} for curated local date-times of several
 * time zones, and for pseudo random instants of the whole supported range (the golden values are the results of
 * Spark's rebaseGregorianToJulianMicros(zone, micros) and rebaseJulianToGregorianMicros(zone, micros), applied to
 * the same 'micros').
 *
 * Usage: java -cp <spark jars> DumpRebaseSamples.java > samples.inc
 */
public class DumpRebaseSamples {
  public static void main(String[] args) {
    RebaseDateTime$ r = RebaseDateTime$.MODULE$;
    String[] zones = {"UTC", "America/Los_Angeles", "Asia/Shanghai", "Europe/Moscow", "Asia/Kolkata", "Europe/Amsterdam",
        "America/St_Johns", "Asia/Kathmandu", "Pacific/Apia", "Africa/Monrovia", "GMT+08:00", "Etc/GMT-14"};
    int[][] dates = {{1, 1, 1}, {1, 1, 2}, {2, 11, 30}, {100, 2, 28}, {100, 3, 1}, {500, 2, 28}, {1000, 2, 28},
        {1000, 3, 1}, {1500, 2, 28}, {1500, 3, 1}, {1582, 10, 4}, {1582, 10, 15}, {1600, 2, 29}, {1700, 3, 1},
        {1800, 6, 15}, {1883, 11, 17}, {1883, 11, 18}, {1893, 10, 31}, {1899, 12, 31}, {1900, 1, 1}, {1901, 5, 5}};
    int[][] times = {{0, 19, 32, 130000}, {23, 59, 59, 999999}};
    for (String zone : zones) {
      ZoneId zid = "GMT+08:00".equals(zone) ? ZoneId.of("GMT+08:00") : ZoneId.of(zone);
      for (int[] d : dates) {
        for (int[] t : times) {
          LocalDateTime ldt = LocalDateTime.of(d[0], d[1], d[2], t[0], t[1], t[2], t[3] * 1000);
          java.time.Instant instant = ldt.atZone(zid).toInstant();
          long micros = Math.multiplyExact(instant.getEpochSecond(), 1_000_000L) + instant.getNano() / 1000;
          System.out.println("{\"" + zone + "\", " + micros + "LL, " + r.rebaseGregorianToJulianMicros(zone, micros)
              + "LL, " + r.rebaseJulianToGregorianMicros(zone, micros) + "LL},");
        }
      }
    }
    // Pseudo random instants between the years 1 and 1900, two directions, with their own golden values.
    Random rnd = new Random(7);
    long lo = -62135596800L, hi = -2208988800L;
    for (String zone : zones) {
      for (int i = 0; i < 10; i++) {
        long micros = (lo + (long) (rnd.nextDouble() * (hi - lo))) * 1_000_000L + rnd.nextInt(1_000_000);
        System.out.println("{\"" + zone + "\", " + micros + "LL, " + r.rebaseGregorianToJulianMicros(zone, micros)
            + "LL, " + r.rebaseJulianToGregorianMicros(zone, micros) + "LL},");
      }
    }
  }
}
