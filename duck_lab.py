# duck_lab.py -- the same Lesson-20 aggregation (id % 100 -> count, sum) with DuckDB, Parquet output
import argparse, glob, hashlib, json, os, shutil, tempfile, time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--json-out", required=True)
    a = p.parse_args()

    t0 = time.perf_counter()
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET threads={a.threads}")
    startup_s = time.perf_counter() - t0

    out = os.path.join(tempfile.gettempdir(), f"duck_lab_out_{int(time.time()*1000)}_{os.getpid()}.parquet")
    q = (f"SELECT (range % 100) AS group_key, count(*) AS cnt, sum(range) AS sum_id "
         f"FROM range({a.rows}) GROUP BY 1")
    plan = "\n".join(str(r[1]) for r in con.execute("EXPLAIN " + q).fetchall())

    t0 = time.perf_counter()
    con.execute(f"COPY ({q}) TO '{out}' (FORMAT PARQUET)")
    elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    rows = [[int(x[0]), int(x[1]), int(x[2])] for x in
            con.execute(f"SELECT group_key, cnt, sum_id FROM read_parquet('{out}') ORDER BY 1").fetchall()]
    verify_s = time.perf_counter() - t0
    md5 = hashlib.md5(json.dumps(rows).encode()).hexdigest()

    res = dict(engine="duckdb", version=duckdb.__version__, rows=a.rows, threads=a.threads,
               startup_s=startup_s, elapsed_s=elapsed, verify_s=verify_s,
               groups=len(rows), total_rows=sum(r[1] for r in rows),
               rows_out=rows, out_md5=md5, plan=plan,
               out_bytes=os.path.getsize(out) if os.path.exists(out) else 0)
    with open(a.json_out, "w") as f:
        json.dump(res, f)
    try:
        os.remove(out)
    except OSError:
        pass


if __name__ == "__main__":
    main()
