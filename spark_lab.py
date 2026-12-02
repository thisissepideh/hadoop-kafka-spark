# spark_lab.py -- instrumented version of the Lesson-20 code
# Core experiment logic (range -> group_key -> groupBy(count,sum) -> write parquet -> verify) is unchanged;
# only timing, plan capture, stage metrics and JSON output were added.
import argparse, contextlib, glob, hashlib, io, json, os, shutil, tempfile, time
import urllib.request
from pyspark.sql import SparkSession, functions as F


def rest(ui, path):
    try:
        with urllib.request.urlopen(ui + "/api/v1" + path, timeout=10) as r:
            return json.load(r)
    except Exception:
        return None


def fetch_stages(spark):
    """Stage metrics from the Spark UI REST API (available on port 4040 in local mode)."""
    ui = spark.sparkContext.uiWebUrl
    if not ui:
        return []
    app = spark.sparkContext.applicationId
    out = []
    for s in rest(ui, f"/applications/{app}/stages") or []:
        if s.get("status") != "COMPLETE" or s.get("numTasks", 0) == 0:
            continue
        sid, att = s["stageId"], s["attemptId"]
        q = rest(ui, f"/applications/{app}/stages/{sid}/{att}/taskSummary?quantiles=0.0,0.5,0.95,1.0") or {}
        rt = q.get("executorRunTime") or [None] * 4
        out.append(dict(
            stageId=sid, name=(s.get("name") or "")[:60], numTasks=s["numTasks"],
            failedTasks=s.get("numFailedTasks", 0),
            inputBytes=s.get("inputBytes", 0),
            shuffleReadBytes=s.get("shuffleReadBytes", 0),
            shuffleWriteBytes=s.get("shuffleWriteBytes", 0),
            memSpill=s.get("memoryBytesSpilled", 0), diskSpill=s.get("diskBytesSpilled", 0),
            executorRunTimeMs=s.get("executorRunTime", 0),
            task_min_ms=rt[0], task_p50_ms=rt[1], task_p95_ms=rt[2], task_max_ms=rt[3],
        ))
    return sorted(out, key=lambda x: x["stageId"])


def capture_explain(df):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode="formatted")
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--master", default="local[4]")
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--partitions", type=int, default=8)
    p.add_argument("--skew", action="store_true", help="create a hot key to test data skew")
    p.add_argument("--aqe", default="true")
    p.add_argument("--mode", choices=["groupby", "join"], default="groupby")
    p.add_argument("--dim-rows", type=int, default=100)
    p.add_argument("--join-hint", default="", help="broadcast | merge | (empty = automatic choice)")
    p.add_argument("--conf", action="append", default=[], help="key=value")
    p.add_argument("--inspect-seconds", type=int, default=0)
    p.add_argument("--json-out", required=True)
    a = p.parse_args()

    t_proc = time.perf_counter()
    b = (SparkSession.builder.master(a.master)
         .appName(f"SparkLab_{a.mode}_p{a.partitions}_skew{a.skew}")
         .config("spark.sql.shuffle.partitions", str(a.partitions))
         .config("spark.sql.adaptive.enabled", a.aqe)
         .config("spark.ui.showConsoleProgress", "false"))
    for kv in a.conf:
        k, v = kv.split("=", 1)
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    startup_s = time.perf_counter() - t_proc

    base = spark.range(0, a.rows, numPartitions=8)

    if a.mode == "groupby":
        if a.skew:
            df = base.withColumn("group_key",
                                 F.when(F.col("id") % 2 == 0, F.lit(0)).otherwise(F.col("id") % 100))
        else:
            df = base.withColumn("group_key", F.col("id") % 100)
        agg = df.groupBy("group_key").agg(F.count("*").alias("cnt"), F.sum("id").alias("sum_id"))
    else:
        k = F.col("id") % a.dim_rows
        if a.skew:
            k = F.when(F.col("id") % 2 == 0, F.lit(0)).otherwise(k)
        fact = base.withColumn("k", k)
        dim = spark.range(0, a.dim_rows, numPartitions=8).select(
            F.col("id").alias("k"), (F.col("id") % 7).alias("grp"))
        if a.join_hint:
            dim = dim.hint(a.join_hint)
        joined = fact.join(dim, "k")
        agg = joined.groupBy(F.col("grp").alias("group_key")).agg(
            F.count("*").alias("cnt"), F.sum("id").alias("sum_id"))

    t0 = time.perf_counter()
    initial_plan = capture_explain(agg)
    plan_s = time.perf_counter() - t0
    print("=== Initial Physical Plan ===")
    print(initial_plan)

    out_dir = os.path.join(tempfile.gettempdir(),
                           f"spark_lab_out_{int(time.time()*1000)}_p{a.partitions}_{os.getpid()}")
    t0 = time.perf_counter()
    agg.write.mode("overwrite").parquet(out_dir)
    elapsed = time.perf_counter() - t0
    time.sleep(1.0)                      # outside the timed section; lets the listener register metrics
    stages = fetch_stages(spark)         # only the stages of the write job

    # output verification (as in Lesson 20) + rows for exact comparison
    t0 = time.perf_counter()
    res = spark.read.parquet(out_dir)
    check = res.agg(F.count("*").alias("groups"), F.sum("cnt").alias("total_rows")).collect()[0]
    rows_out = [[int(r["group_key"]), int(r["cnt"]), int(r["sum_id"])]
                for r in res.orderBy("group_key").collect()]
    verify_s = time.perf_counter() - t0
    md5 = hashlib.md5(json.dumps(rows_out).encode()).hexdigest()

    files = glob.glob(os.path.join(out_dir, "*.parquet"))
    out_bytes = sum(os.path.getsize(f) for f in files)

    # Final plan (after execution; with AQE it has isFinalPlan=true). Extra run, outside the timing
    agg.collect()
    final_plan = capture_explain(agg)

    print(f"Elapsed (action+write): {elapsed:.2f}s | Output: {out_dir}")
    print(f"Verification -> groups={check['groups']}, total_rows={check['total_rows']}")

    result = dict(
        master=a.master, rows=a.rows, partitions=a.partitions, aqe=a.aqe, mode=a.mode,
        skew=a.skew, dim_rows=a.dim_rows, join_hint=a.join_hint, confs=a.conf,
        spark_version=spark.version, default_parallelism=spark.sparkContext.defaultParallelism,
        startup_s=startup_s, plan_s=plan_s, elapsed_s=elapsed, verify_s=verify_s,
        groups=int(check["groups"]), total_rows=int(check["total_rows"]),
        rows_out=rows_out, out_md5=md5, out_files=len(files), out_bytes=out_bytes,
        initial_plan=initial_plan, final_plan=final_plan, stages=stages,
    )
    with open(a.json_out, "w") as f:
        json.dump(result, f)

    shutil.rmtree(out_dir, ignore_errors=True)   # clean up temporary output (as in Lesson 20)
    if a.inspect_seconds > 0:
        print(f"Spark UI alive at {spark.sparkContext.uiWebUrl} for {a.inspect_seconds}s ...")
        time.sleep(a.inspect_seconds)
    spark.stop()


if __name__ == "__main__":
    main()
