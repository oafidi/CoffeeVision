# Get the dataset with DVC

The images are too large for GitHub, so we store them in a private [Google Drive folder](https://drive.google.com/drive/folders/1Qfyc2Ad5re6xfW-_fMAsxeE6FwSQkJhj). Git only keeps `data/raw.dvc`, a small file that says which version of the dataset to use. DVC reads it and downloads the right files.

## First time

### 1. Install the project

```bash
git clone https://github.com/oafidi/CoffeeVision.git
cd CoffeeVision
make install
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Get your Google client ID and secret

Each person creates their own. It is free. Use the Google account that was invited to the Drive folder.

1. [Create a Google Cloud project](https://console.cloud.google.com/projectcreate).
2. Open the [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com) page and click **Enable**.
3. Open **Google Auth Platform** and click **Get started**. Choose any app name, such as `CoffeeVision DVC`, then select **External**.
4. Open **Audience**. Under **Test users**, add your Google address.
5. Open **Clients**, click **Create client** and choose **Desktop app**.
6. Copy the client ID and the client secret. Google may not show the secret again.

### 3. Connect DVC to Google Drive

```bash
dvc remote modify --local storage gdrive_client_id YOUR_CLIENT_ID
dvc remote modify --local storage gdrive_client_secret YOUR_CLIENT_SECRET
```

Do not forget `--local`: it keeps your secret out of Git.

### 4. Download the data

```bash
dvc pull
```

Log in with the invited account in the browser. If Google says the app is not verified, continue: it is your own app. You should then have 721 images and 721 labels in `data/raw/`.

## Everyday use

Get the latest version:

```bash
git pull
dvc pull
```

Publish a new version, after changing `data/raw/`:

```bash
dvc add data/raw
dvc push
git add data/raw.dvc
git commit -m "data: describe the change"
git push
```

Use an older version of the data:

```bash
git log --oneline -- data/raw.dvc
git checkout COMMIT -- data/raw.dvc
dvc pull
```

Go back to the current version:

```bash
git restore --staged --worktree data/raw.dvc
dvc pull
```

## Common problems

| Problem | Solution |
| --- | --- |
| Access blocked | Add your address in **Test users** |
| File or folder not found | Log in with the account invited to the Drive folder |
| Login expired | Log in again. This can happen every 7 days |
| Download stopped | Run `dvc pull` again |

## Rules

- Never share or commit your client secret, its JSON file or `.dvc/config.local`.
- Never change files directly in the Drive folder.
- Keep the Drive folder private. Its owner adds and removes members.
