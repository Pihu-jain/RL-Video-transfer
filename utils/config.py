CFG = {
    'n_nodes': 30,
    'buffer_size': 60,         # smoother latency and fewer drops
    'battery_init': 150.0,     # longer operation window
    'frame_rate': 0.5,         # moderate load
    'step_time': 1.0,
    'max_steps': 2000,
    'train_episodes': 80,     # better convergence
    'steps_per_episode': 1000, # learn long-term battery management
    'save_every': 50,
    'print_every': 5,
    'device': 'cpu'            # or 'cuda' if available
}
