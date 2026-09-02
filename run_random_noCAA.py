import local_beflearn as lb
import local_fixes as lf
import run_local_study as rls

SEEDS = [42, 123, 2024]


def run():
    for seed in SEEDS:
        tag = "Random-noCAA"
        if rls.run_done(tag, seed):
            print(f"[skip] {tag}/seed{seed}")
            continue
        import heterofl_vgg11bn_kaggle as het
        het.SEED = seed
        het.set_seed(seed)
        client_ds, test_ds, proxy_loader = lf.build_datasets_v2(42)
        tier_map = {c: het.get_client_tier(c) for c in range(het.NUM_CLIENTS)}
        global_model = het.HeteroVGG(1.0).to(lf.DEVICE)
        perms = lf.build_permutations_v2(global_model, "Random",
                                         proxy_loader=None, seed=seed)
        import structural_beflearn_kaggle as sb
        sb.apply_channel_permutation(global_model, perms)

        round_data = []
        import flwr as fl
        from flwr.common import ndarrays_to_parameters
        strategy = lb.CAAStrategy(
            global_model=global_model, client_tier_map=tier_map,
            global_round_tracker=round_data, use_gamma=False,
            fraction_fit=1.0, fraction_evaluate=1.0,
            min_fit_clients=het.NUM_CLIENTS,
            min_evaluate_clients=het.NUM_CLIENTS,
            min_available_clients=het.NUM_CLIENTS,
            initial_parameters=ndarrays_to_parameters(
                [v.cpu().numpy() for v in global_model.state_dict().values()]))

        def client_fn(cid: str):
            c = int(cid)
            return lf.FixedRecalClient(
                cid=c, train_dataset=client_ds[c], test_dataset=test_ds,
                global_model=global_model, tier=tier_map[c]).to_client()

        fl.simulation.start_simulation(
            client_fn=client_fn, num_clients=het.NUM_CLIENTS,
            config=fl.server.ServerConfig(num_rounds=het.NUM_ROUNDS),
            strategy=strategy, client_resources=lb.LOCAL_CLIENT_RESOURCES,
            ray_init_args=lb.LOCAL_RAY_INIT)

        import os, torch
        os.makedirs(lf.CKPT_DIR, exist_ok=True)
        torch.save({"condition": tag, "seed": seed, "partition_seed": 42,
                    "state_dict": {k: v.cpu() for k, v
                                   in strategy.global_model.state_dict().items()},
                    "perms": [p.tolist() for p in perms],
                    "tier_map": tier_map, "rounds": het.NUM_ROUNDS},
                   lf.ckpt_path(tag, seed, 42))
        rls.save_run(tag, seed, round_data)
        rls.merge_all()
        ev = [e for e in round_data if "accuracy" in e]
        if ev:
            print(f"[{tag}/seed{seed}] final:", {k: ev[-1].get(k)
                  for k in ("accuracy", "tier_acc", "jfi")})


if __name__ == "__main__":
    run()
