-- name: funnel_by_run
-- How many tasks survive each stage, per run.
SELECT run_name, requested, generated, valid, unique_tasks, shipped,
       round(shipped / requested, 3) AS yield, attempts_per_task, target_model, sandbox
FROM runs ORDER BY run_name;

-- name: outcome_by_family
-- Which task families calibrate well, and which come out too easy or unsolved.
SELECT family,
       count(*) FILTER (WHERE solve_rate IS NOT NULL)            AS evaluated,
       count(*) FILTER (WHERE status = 'ship')                   AS shipped,
       count(*) FILTER (WHERE status IN ('drop_too_easy', 'rewrite_harder')) AS too_easy,
       count(*) FILTER (WHERE status = 'drop_unsolved')          AS unsolved,
       round(avg(solve_rate), 2)                                 AS mean_solve_rate
FROM tasks GROUP BY family ORDER BY shipped DESC, evaluated DESC;

-- name: rejection_reasons
-- Why candidate tasks never reached evaluation.
SELECT rejection_reason, count(*) AS tasks
FROM tasks WHERE status LIKE 'rejected:%'
GROUP BY rejection_reason ORDER BY tasks DESC;

-- name: rescued_by_stage
-- Did hardening and clarifying earn their cost? Children by stage and outcome.
SELECT stage, count(*) AS tasks,
       count(*) FILTER (WHERE status = 'ship') AS shipped,
       count(*) FILTER (WHERE status LIKE 'rejected:%') AS rejected
FROM tasks GROUP BY stage ORDER BY stage;

-- name: hardest_tests
-- The hidden tests the target model fails most often (where difficulty actually comes from).
SELECT t.entry_point, f.test_name, count(*) AS failed_attempts
FROM attempts a
JOIN tasks t USING (run_name, task_id),
     UNNEST(a.failing_tests) AS f(test_name)
WHERE NOT a.solved
GROUP BY t.entry_point, f.test_name
ORDER BY failed_attempts DESC LIMIT 10;

-- name: near_misses
-- Failed attempts that passed at least 80% of tests: candidates for clarify or human review.
SELECT t.entry_point, t.status, count(*) AS near_miss_attempts
FROM attempts a JOIN tasks t USING (run_name, task_id)
WHERE NOT a.solved AND a.tests_total > 0 AND a.tests_passed >= 0.8 * a.tests_total
GROUP BY t.entry_point, t.status ORDER BY near_miss_attempts DESC LIMIT 10;
