# Training guide

Each experiment is a pull request that changes `configs/config.yaml`. The training runs on the Kaggle account of the member who pushed, and the results appear as a comment in the pull request.

For now, `kaggle/run.py` only saves **fake scores**, to test the setup. The real training is added with the training base.

## Start an experiment

```bash
git switch main
git pull
git switch -c exp/yolov9c-none-960
# change configs/config.yaml
git commit -am "exp: train yolov9c with 960 pixel images"
git push -u origin exp/yolov9c-none-960
```

Then open a pull request to `main`.

- The branch name must start with `exp/`. The rest is the name of the run in MLflow.
- **Every push to the pull request starts a new training**, so push only when the config is ready.
- If the comment says that the training is still running, open the GitHub Actions page later and click **Re-run failed jobs**. This does not start a second training.
- Merge only if the result is better than the config in `main`. Otherwise, close the pull request: the run stays in MLflow.

All the runs are in the MLflow experiment `/coffee_vision` on Databricks.

## Setup for each member (once)

1. Verify your phone number on Kaggle. The GPU and the internet access need it.
2. Create a Kaggle API token and add it to the GitHub secrets of the project. The name of the secret is in `kaggle/members.json`.
3. Write your Kaggle user name in `kaggle/members.json`.

Never write a token in the code, a pull request or a message on GitHub.
