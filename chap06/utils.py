"""
Older helpers, used by the scripts of Chapter 7: play episodes with
`agent.policy`, optionally saving a GIF, and plot a log file.
"""
import os

import numpy as np

def _label_with_episode_number(frame, episode_num, step_num):
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    drawer = ImageDraw.Draw(im)
    if np.mean(im) < 128: # for dark image
        text_color = (255, 255, 255)
    else:
        text_color = (0, 0, 0)
    drawer.text((im.size[0]/20, im.size[1]/18),
                f'Episode: {episode_num+1}, Steps: {step_num+1}',
                fill=text_color)
    return im


def validate(env, agent, num_episodes=10, max_steps=None, gif_file=None):
    frames, scores, steps = [], [], []
    if gif_file:
        if env.render_mode != 'rgb_array':
            raise ValueError('To save a GIF, the environment must be in rgb_array render mode.')
        if not gif_file.endswith('.gif'):
            gif_file += '.gif'
    for i in range(num_episodes):
        state = env.reset()[0]
        ep_reward = 0
        step = 0
        while True:
            step += 1
            if gif_file is not None and env.render_mode == 'rgb_array':
                frame = env.render()
                frames.append(_label_with_episode_number(frame, i, step))
            action = agent.policy(state) 
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            ep_reward += reward
            if max_steps is not None and step > max_steps:
                done = True
            if done:
                if gif_file is not None and env.render_mode == 'rgb_array':
                    frame = env.render()
                    frames.append(_label_with_episode_number(frame, i, step))
                break
        # while-loop ends here
        scores.append(ep_reward)
        steps.append(step)
        print(f'\repisode: {i}, reward: {ep_reward:.2f}, steps: {step}')
    # for-loop ends here
    if gif_file is not None:
        import imageio
        imageio.mimwrite(os.path.join('./', gif_file), frames, duration=1000/60)
    print('\nAverage episodic score: ', np.mean(scores))
    print('\nAverage episodic steps: ', np.mean(steps))



## plotting data file
def plot_datafile(filename:str, column_names:list, title:str):
    import pandas as pd
    df = pd.read_csv(filename, sep='\t')
    df.head()
    df.columns = column_names
    ax = df.plot(x=column_names[0], y=column_names[1])
    df.plot(x=column_names[0], y=column_names[2], ax=ax, lw=3)
    df.plot(x=column_names[0], y=column_names[3], ax=ax, lw=3)
    ax.grid()
    ax.set_ylabel('Episodic Rewards')
    ax.set_title(title)

