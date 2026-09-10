import pytest

from fluxvla.engines.runners.libero_eval_runner import LiberoEvalRunner


def test_load_completed_episode_results_ignores_unfinished_episode(tmp_path):
    (tmp_path / 'rank0.txt').write_text(
        'Evaluating Task 0, Trial 0\n'
        'Success: True\n'
        'Evaluating Task 1, Trial 2\n',
        encoding='utf-8')
    (tmp_path / 'rank1.txt').write_text(
        'Evaluating Task 0, Trial 1\n'
        'Success: False\n', encoding='utf-8')

    assert LiberoEvalRunner._load_completed_episode_results(tmp_path) == {
        (0, 0): True,
        (0, 1): False,
    }


def test_load_completed_episode_results_rejects_conflicts(tmp_path):
    (tmp_path / 'rank0.txt').write_text(
        'Evaluating Task 0, Trial 0\nSuccess: True\n', encoding='utf-8')
    (tmp_path / 'resume-rank0.txt').write_text(
        'Evaluating Task 0, Trial 0\nSuccess: False\n', encoding='utf-8')

    with pytest.raises(ValueError, match='Conflicting completed results'):
        LiberoEvalRunner._load_completed_episode_results(tmp_path)


def test_failed_run_recovers_expected_44_episodes(tmp_path):
    missing_ids = {43, 45, 46, 47, 48, 49}
    rank_logs = [[] for _ in range(6)]
    for episode_id in range(50):
        if episode_id in missing_ids:
            continue
        task_id, trial_id = divmod(episode_id, 5)
        rank_logs[episode_id % 6].append(
            f'Evaluating Task {task_id}, Trial {trial_id}\n'
            f'Success: {episode_id % 2 == 0}\n')
    for rank, records in enumerate(rank_logs):
        (tmp_path / f'rank{rank}.txt').write_text(
            ''.join(records), encoding='utf-8')

    results = LiberoEvalRunner._load_completed_episode_results(tmp_path)

    assert len(results) == 44
    completed_ids = {task_id * 5 + trial_id for task_id, trial_id in results}
    assert set(range(50)) - completed_ids == missing_ids
