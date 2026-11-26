"""A deterministic experiment against real Gymnasium. No model, no rendering."""
from importlib.metadata import version


def run():
    import gymnasium as gym

    if version('gymnasium') != '1.1.1':
        raise RuntimeError('Expected gymnasium==1.1.1 for this lesson')
    # S is start, G is goal; action 0 = left (wall), 2 = right (goal).
    for name, limit, action, expected in (
        ('wall_at_deadline', 1, 0, (0, 0.0, False, True)),
        ('goal_before_deadline', 2, 2, (1, 1.0, True, False)),
        ('goal_at_deadline', 1, 2, (1, 1.0, True, True)),
    ):
        env = gym.make('FrozenLake-v1', desc=['SG', 'FF'], is_slippery=False,
                       max_episode_steps=limit)
        try:
            env.reset(seed=7)
            obs, reward, terminated, truncated, _ = env.step(action)
            actual = (int(obs), float(reward), bool(terminated), bool(truncated))
            print(f'{name}: {actual}')
            if actual != expected:
                raise AssertionError((name, expected, actual))
        finally:
            env.close()


if __name__ == '__main__':
    run()
