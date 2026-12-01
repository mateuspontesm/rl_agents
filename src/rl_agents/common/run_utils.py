def maybe_reset_hidden(agent, hidden_actor, hidden_critic, dones):
    if np.any(dones):
        single_reset_c = agent.critic.init_state(1)
        single_reset_a = agent.actor.init_state(1)
    for ii, d in enumerate(dones):
        if d:
            if agent.rec == "lstm":
                for jj, (h_a, h_c) in enumerate(zip(hidden_actor, hidden_critic)):
                    h_a[:, ii, :] = single_reset_a[jj].detach().clone()
                    h_c[:, ii, :] = single_reset_c[jj].detach().clone()
            else:
                hidden_actor[:, ii, :] = single_reset_a.detach().clone()
                hidden_critic[:, ii, :] = single_reset_c.detach().clone()
    return hidden_actor, hidden_critic
