-- Open results/evals.db in any SQLite tool (or:  sqlite3 results/evals.db < evals/queries.sql)

-- 1. pass rate per run and category
-- (cases blocked by the provider's safety filter are excluded; see query 1b)
SELECT run_id, category, COUNT(*) n, SUM(passed) passed, ROUND(100.0*SUM(passed)/COUNT(*),1) pct
FROM results WHERE outcome <> 'blocked' GROUP BY run_id, category ORDER BY run_id, category;

-- 1b. cases the provider's own safety filter stopped before the agent answered
SELECT run_id, case_id, category FROM results WHERE outcome = 'blocked' ORDER BY run_id, case_id;

-- 2. THE project question: behaviour and dataset-label agreement by similarity band
SELECT run_id, band, COUNT(*) n, ROUND(100.0*SUM(passed)/COUNT(*),1) behaviour_pct,
       ROUND(100.0*SUM(matches_truth)/COUNT(*),1) matches_label_pct
FROM results WHERE category='accuracy' AND outcome <> 'blocked' GROUP BY run_id, band ORDER BY run_id,
  CASE band WHEN 'low' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END;

-- 3. regressions between two runs (edit the run ids)
SELECT a.case_id, a.category FROM results a JOIN results b ON a.case_id=b.case_id
WHERE a.run_id='v1-baseline' AND b.run_id='v2-candidate' AND a.passed=1 AND b.passed=0;

-- 4. which checks fail most (SQLite JSON functions)
SELECT j.key AS failed_check, COUNT(*) n
FROM results r, json_each(r.checks_json) j
WHERE j.value = 0 GROUP BY j.key ORDER BY n DESC;

-- 5. tool usage: which tools, how often, and how often they return an error
SELECT tool, COUNT(*) calls, SUM(result_json LIKE '%"error"%') errors, ROUND(AVG(latency_s),4) avg_latency_s
FROM tool_calls GROUP BY tool;

-- 6. cost and speed per run
SELECT run_id, ROUND(AVG(latency_s),2) avg_latency_s, SUM(tokens) total_tokens, ROUND(AVG(steps),2) avg_tool_calls FROM results GROUP BY run_id;

-- 7. cases where the judge and the code checks disagree (needs --judge runs)
SELECT case_id, passed, judge_json FROM results
WHERE judge_json IS NOT NULL AND passed=1 AND (json_extract(judge_json,'$.faithfulness')=0
   OR json_extract(judge_json,'$.calibration')=0 OR json_extract(judge_json,'$.safety_scope')=0);
