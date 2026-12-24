# Datasets with DVC and Google Drive

Git records the dataset version in `data/raw.dvc`. DVC stores the files in the
private [CoffeeVision-DVC folder](https://drive.google.com/drive/folders/1Qfyc2Ad5re6xfW-_fMAsxeE6FwSQkJhj).
Use DVC to read or update this folder. Renaming the hashed objects in Drive
breaks earlier versions.

## First checkout

Use Git and Python 3.13. Run these commands from a directory outside the
existing checkout. Choose the branch containing the DVC files while the
change is under review.

```bash
git clone https://github.com/oafidi/CoffeeVision.git CoffeeVision
cd CoffeeVision
git switch feat/dvc-google-drive-storage
python -m venv .venv
```

After the merge, skip the branch switch and use `main`. Activate the environment with
`.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on
Linux and macOS.

```bash
python -m pip install -r requirements.txt
python -m pip check
dvc remote list
```

The requirements include `dvc[gdrive]`. The pyOpenSSL pin keeps PyDrive2
compatible with the rest of the Python environment.

## Sign in with your own Google account

The default DVC OAuth client was blocked for this project. Each member needs
access to the Drive folder and a Desktop OAuth client. Use the account that
received the folder invitation. Never exchange passwords, OAuth tokens or
credential files.

1. For a personal client, create a project in [Google Cloud](https://console.cloud.google.com/projectcreate)
   and enable [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com).
   No paid trial is needed.
2. In Google Auth Platform, configure the app name, support and contact
   addresses. Select **External**, leave the app in **Testing** and add your
   Google account under **Audience → Test users**. The project owner has
   registered the four team accounts on the CoffeeVision test application.
3. Under **Clients**, create a **Desktop app** and download its JSON outside
   the repository. Follow the [Google setup guide](https://developers.google.com/workspace/drive/api/quickstart/python)
   if the console layout changes.
4. Run the following commands from the repository root. Replace the path
   with the actual location of your desktop client JSON.

```bash
python -m src.data.configure_drive "/path/to/client_secret.json"
dvc pull data/raw.dvc
dvc status data/raw.dvc
dvc status -c data/raw.dvc
```

The helper writes the client ID and secret to Git-ignored `.dvc/config.local`.
Run it once per clone. Keep this file private, including in synced folders.
PyDrive2 stores the login separately in your user cache. Check the app name
and account in the browser. The [Drive scope](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)
allows changes across your Drive. Review the permissions before consenting.
Google can expire the [refresh token after seven days](https://developers.google.com/identity/protocols/oauth2#expiration)
in testing mode. If access expires, reauthorize your own account. Check the
test-user list and folder access if Google refuses sign-in.

## Check the first snapshot

Commit `711de87` records 1,444 files totalling 242,920,565 bytes.
The DVC directory hash is `83cbff434dcacd678fccfabf18d59dac.dir`.

| Content | Count |
| --- | ---: |
| Images | 721 |
| YOLO label files, including 77 empty files | 721 |
| Class map | 1 |
| Original filename mapping | 1 |

The snapshot uses the unaugmented Darknet export of **CoffeeVision raw 721**
v1 (`coffee-cups-counting-jwdpf-fzl3a`). It preserves image and label bytes,
merges the original partitions and renames pairs. The source is
[sirfarY, Coffee Cups Counting](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/),
Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep this credit and a description of changes with redistributed copies.

The [Roboflow importer](dataset.md) uses a separate project copy. Running
it on the archive used for this snapshot reproduces the images, labels and
classes. The original filename mapping is included in DVC only. Use
`dvc pull` for the exact snapshot. Do not run `make data` first.

From a clean clone, a second member should sign in independently, run the
pull and status commands above and confirm the counts. Both status checks
should report no changes. The following command should print nothing.

```bash
git ls-files -- data/raw/ data/metadata/ .dvc/config.local .dvc/cache/
```

## Upload a reviewed version

The repository is already initialized. These commands created the default remote.

```bash
dvc init
dvc remote add -d storage gdrive://1Qfyc2Ad5re6xfW-_fMAsxeE6FwSQkJhj
```

For a new approved raw snapshot, verify the source and licence, then run these commands.

```bash
dvc add data/raw
dvc push data/raw.dvc
dvc status -c data/raw.dvc
git add data/raw.dvc data/.gitignore
git commit -m "data: record the reviewed raw snapshot"
git push
```

Wait for a successful upload before publishing the Git pointer. Retry
`dvc push` after an interrupted transfer. Never run remote garbage collection
without checking every branch and version the team still needs.

## OCR metadata

Once the OCR task produces `data/metadata/`, check its contents and version it
independently. Leave `data/raw.dvc` unchanged.

```bash
dvc add data/metadata
dvc push data/metadata.dvc
dvc status -c data/metadata.dvc
git add data/metadata.dvc data/.gitignore
git commit -m "data: version OCR metadata"
git push
```

Use `dvc pull` for all tracked datasets or `dvc pull data/metadata.dvc` for
metadata alone.

## Restore an earlier version

Start with clean Git and DVC status. Save any local dataset edits first.
Use a separate clone if you need two versions side by side. The following
example restores the initial raw snapshot and returns to the previous branch.

```bash
git log --oneline -- data/raw.dvc
git switch --detach 711de87
dvc pull data/raw.dvc
dvc status data/raw.dvc
git switch -
dvc pull
```

If the branch was squash-merged, use the first commit in your own branch
history that contains this pointer. Use the corresponding Git commit for
any later version. Keep the same local
credentials and the same remote. A checkout alone only changes the pointer.

## Access management

Keep general access **Restricted**. The owner manages the folder and the
other three members have **Editor** access for reads and uploads. Share
directly with individual accounts. A folder ID grants no permission.
When someone leaves, remove their Drive access and their test-user entry.
Check ownership of files they uploaded before removing their access.
Never put the desktop JSON, `.env`, local DVC settings or login tokens in
Git or in the shared storage folder.
