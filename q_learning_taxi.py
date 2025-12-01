import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time # Imported for potential future use or separation of execution


def update_q_table(Q, current_state, action, reward, next_state, learning_rate, discount_factor):
    """
    Applies the Q-learning update rule to modify the Q-value for the (current_state, action) pair.
    
    Q(s,a) <- Q(s,a) + alpha [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
    
    Args:
        Q (np.array): The Q-table.
        current_state (int): The state 's' where the action 'a' was taken.
        action (int): The action 'a' that was performed.
        reward (float): The immediate reward 'r' received.
        next_state (int): The next state 's'' observed.
        learning_rate (float): The learning rate 'alpha'.
        discount_factor (float): The discount factor 'gamma'.
        
    Returns:
        np.array: The updated Q-table.
    """
    
    # Estimate of optimal future value from the next state (max_a' Q(s',a'))
    max_future_q = np.max(Q[next_state, :])
    
    # Temporal Difference (TD) Target: r + gamma * max_a' Q(s',a')
    td_target = reward + discount_factor * max_future_q
    
    # TD Error: Target - Current Q-value (td_target - Q(s,a))
    td_error = td_target - Q[current_state, action]
    
    # Q-value update
    Q[current_state, action] += learning_rate * td_error

    return Q


def epsilon_greedy(Q, state, epsilon):
    """
    Selects an action based on the epsilon-greedy policy.
    With probability epsilon, chooses a random action (exploration).
    Otherwise, chooses the action with the highest Q-value (exploitation).
    
    Args:
        Q (np.array): The Q-table.
        state (int): The current state.
        epsilon (float): The probability threshold for exploration.
        
    Returns:
        int: The selected action.
    """
    n_actions = Q.shape[1]

    # Exploration: Choose a random action
    if np.random.uniform(0, 1) < epsilon:
        return np.random.randint(n_actions)

    # The int() conversion ensures compatibility with env.step()
    return int(np.argmax(Q[state, :]))


if __name__ == "__main__":
    # Initialize the Taxi-v3 environment

    env = gym.make("Taxi-v3", render_mode="rgb_array") 

    # Initialize the Q-table to zeros
    q_table = np.zeros([env.observation_space.n, env.action_space.n])

    # Hyperparameters
    alpha = 0.1             # Learning rate (alpha)
    gamma = 0.99            # Discount factor (gamma)
    epsilon_start = 0.2     # Initial exploration rate
    epsilon_min = 0.01      # Minimum exploration rate
    epsilon_decay = 0.999   # Decay factor applied after each episode

    # Training parameters
    n_episodes = 2000       # Total number of episodes for training
    max_steps_per_episode = 200 # Maximum steps before episode truncation
    total_rewards_list = []
    current_epsilon = epsilon_start

    print("Starting Q-learning training for Taxi-v3...")

    for episode in range(n_episodes):
        # Reset the environment and get the initial state
        current_state, _ = env.reset()
        episode_reward = 0.0

        for step in range(max_steps_per_episode):
            # 1. Choose action using the epsilon-greedy policy
            chosen_action = epsilon_greedy(Q=q_table, state=current_state, epsilon=current_epsilon)

            # 2. Execute the action in the environment
            new_state, step_reward, terminated, truncated, info = env.step(chosen_action)
            episode_finished = terminated or truncated

            episode_reward += step_reward
            # Aucun traitement supplémentaire nécessaire ici — la mise à jour de la Q-table est effectuée juste après.
            # On pourrait ajouter du rendu, du logging détaillé ou un critère d'arrêt anticipé si nécessaire.
            q_table = update_q_table(
                Q=q_table, 
                current_state=current_state, 
                action=chosen_action, 
                reward=step_reward, 
                next_state=new_state, 
                learning_rate=alpha, 
                discount_factor=gamma
            )

           
            current_state = new_state

        
            if episode_finished:
                break

        # Decay epsilon to reduce exploration over time
        if current_epsilon > epsilon_min:
            current_epsilon *= epsilon_decay
            # Ensure epsilon does not drop below the minimum threshold
            if current_epsilon < epsilon_min:
                current_epsilon = epsilon_min

        # Log results
        print(f"Episode {episode + 1}/{n_episodes}: Total Reward = {episode_reward:.2f} | Epsilon = {current_epsilon:.4f}")
        total_rewards_list.append(episode_reward)

    print("\n--- Training Complete ---")
    print(f"Average total reward over {n_episodes} episodes: {np.mean(total_rewards_list):.2f}")

    # Plotting the training performance
    plt.figure(figsize=(10, 5))
    plt.plot(total_rewards_list)
    plt.xlabel("Episode Number")
    plt.ylabel("Accumulated Reward")
    plt.title("Q-learning Performance on Taxi-v3 Environment")
    plt.grid(True)
    plt.show()

    # --- Evaluation Phase ---
    print("\nStarting evaluation using the learned Q-table (Greedy Policy)...")

    # Re-initialize the environment for human visualization during evaluation
    env.close()
    env = gym.make("Taxi-v3", render_mode="human")
    
    n_eval_episodes = 5
    evaluation_rewards = []
    
    for eval_ep in range(n_eval_episodes):
        state_eval, _ = env.reset()
        total_reward_eval = 0
        
        print(f"\n--- Evaluation Run {eval_ep + 1} ---")
        
        for t in range(max_steps_per_episode):
            # Greedy action selection (epsilon = 0 implicitly)
            # Choose the action with the maximum Q-value for the current state
            greedy_action = int(np.argmax(q_table[state_eval, :]))
            
            # Step in the environment
            new_state_eval, reward_eval, terminated_eval, truncated_eval, info_eval = env.step(greedy_action)
            
            total_reward_eval += reward_eval
            state_eval = new_state_eval
            
            if terminated_eval or truncated_eval:
                break
        
        print(f"Evaluation Run {eval_ep + 1} finished in {t+1} steps with Total Reward = {total_reward_eval}")
        evaluation_rewards.append(total_reward_eval)

    print(f"\nEvaluation complete. Average reward over {n_eval_episodes} runs: {np.mean(evaluation_rewards):.2f}")
    
    env.close()