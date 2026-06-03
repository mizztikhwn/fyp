param(
    [string]$RemoteUrl = 'https://github.com/mizztikhwn/fyp.git',
    [string]$Branch = 'main'
)

Write-Host "Starting Git initialization and push to $RemoteUrl"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git is not installed or not in PATH. Install Git and retry."
    exit 1
}

Set-Location -Path (Split-Path -Path $MyInvocation.MyCommand.Definition -Parent)

if (-not (Test-Path .git)) {
    git init
    Write-Host "Initialized empty Git repository."
} else {
    Write-Host "Git repository already initialized."
}

git add --all

$status = git status --porcelain
if ($status) {
    git commit -m "Initial commit"
    Write-Host "Committed files."
} else {
    Write-Host "No changes to commit."
}

git remote remove origin 2>$null | Out-Null
git remote add origin $RemoteUrl
git branch -M $Branch

Write-Host "Pushing to $RemoteUrl ($Branch). You may be prompted for credentials."
git push -u origin $Branch

Write-Host "Done. Verify the repository on GitHub: $RemoteUrl"
