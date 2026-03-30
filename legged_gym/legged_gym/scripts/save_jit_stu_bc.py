import os, sys
sys.path.append("../../../rsl_rl")
import torch
import torch.nn as nn
from rsl_rl.modules.dagger_actor import DAggerActor, get_activation
import argparse
from legged_gym.gym_utils import get_load_path

def play(args):
    load_run = "../../logs/{}/{}".format(args.proj_name, args.exptid)
    checkpoint = args.checkpoint
    history_len = 10
    # Load the dimensions differently.
    device = torch.device('cpu')
    # Load the training cfg before.
    policy = DAggerActor(num_observations=num_observations,
                           num_actions=num_actions,
                           actor_hidden_dims=[1024, 1024, 1024],
                           history_latent_dim=128,
                           num_hist=history_len, activation="elu",
                           ).to(device)
    load_path, checkpoint = get_load_path(root=load_run, checkpoint=checkpoint)
    load_run = os.path.dirname(load_path)
    print(f"Loading model from: {load_path}")
    ac_state_dict = torch.load(load_path, map_location=device)
    policy.load_state_dict(ac_state_dict['model_state_dict'], strict=False)
    
    policy = policy.to(device)#.cpu()
    if not os.path.exists(os.path.join(load_run, "traced")):
        os.mkdir(os.path.join(load_run, "traced"))

    # Save the traced actor
    policy.eval()
    with torch.no_grad(): 
        num_envs = 2
        
        obs_input = torch.ones(num_envs, num_observations, device=device)
        print("obs_input shape: ", obs_input.shape)
        
        traced_policy = torch.jit.trace(policy, obs_input)
        
        save_path = os.path.join(load_run, "traced", args.exptid + "-" + str(checkpoint) + "-jit.pt")
        traced_policy.save(save_path)
        print("Saved traced_actor at ", os.path.abspath(save_path))
        print("Robot: ", args.robot)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--proj_name', type=str)
    parser.add_argument('--exptid', type=str)
    parser.add_argument('--checkpoint', type=int, default=-1)
    parser.add_argument('--robot', type=str, default="t1_stu") # options: g1_stu, t1_stu

    args = parser.parse_args()
    play(args)
