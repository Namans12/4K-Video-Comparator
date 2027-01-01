<p align="center"><img src="docs/images/social-preview.png" alt="Videolyzer, 4K Video Comparator: which version should I keep?" width="100%"></p>

<h1 align="center">4K Video Comparator</h1>

<p align="center">
  <b>Have the same movie in several versions? This app looks at the actual picture and tells you which one to keep.</b>
</p>

<p align="center">
  <a href="https://github.com/Namans12/4K-Video-Comparator/actions/workflows/tests.yml"><img src="https://github.com/Namans12/4K-Video-Comparator/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://github.com/Namans12/4K-Video-Comparator/releases/latest"><img src="https://img.shields.io/badge/download-0.7.0-2F8CFF" alt="Download 0.7.0"></a>
  <img src="https://img.shields.io/badge/Windows-11-0078D4" alt="Windows 11">
  <img src="https://img.shields.io/badge/NVIDIA-RTX%2030%20series-76B900" alt="NVIDIA RTX 30 series">
  <img src="https://img.shields.io/badge/works-offline-555" alt="Works offline">
</p>

A 60 GB file is not always better than a 20 GB one, and a "4K HDR" label is not always true. 4K Video Comparator (also called Videolyzer) lines up your files frame by frame, measures the picture, checks what your TV can really play, and gives one plain answer: **keep this one, delete that one, and here is why.**

![The result of a comparison](docs/images/result.png)

## What it does

- **Compares the real picture.** Sharpness, fine texture, noise, colour steps, compression damage and motion, measured on the same frames of each file.
- **Sees through labels.** HDR10, HDR10+ and Dolby Vision count only when they are really in the file. An upscaled "4K" file does not win just for its name.
- **Knows your screen.** It says whether a file plays well on the TV, laptop or tablet, including sound and subtitles. Included: Sony BRAVIA 8 II, ASUS Vivobook Pro 16X OLED and Samsung Galaxy Tab S9 Ultra.
- **Learns from your own TV.** A short TV test with small clips replaces guesses with what your TV really did.
- **Makes the best of both.** If one file has the better picture and another the better sound, it can copy both into one new file, without changing either.
- **Stays on your computer.** Your films are only read. Nothing is uploaded, and no internet is needed to compare files.

| Quick | Full |
|---|---|
| Seconds | Usually 10 to 30 minutes per pair of films |
| Reads the file details: size, format, HDR, sound, subtitles | Also measures the picture itself |
| Good for a first look at many files | Good for deciding what to delete |

## Install

You need **Windows 11**, an **NVIDIA graphics card** and free space: about **35 GB on D:** (download and app) and **10 GB on C:** while it installs.

Open PowerShell and run this one command. It downloads the setup in parts, checks that nothing is damaged, and opens it:

```powershell
irm https://raw.githubusercontent.com/Namans12/4K-Video-Comparator/main/install.ps1 | iex
```

Keep the folder the setup suggests, wait a few minutes, then open **4K Video Comparator** from your desktop.

<details>
<summary><b>If this repository is still private for you</b></summary>

The command above only works once the repository is public. Until then, people with access can use the [GitHub CLI](https://cli.github.com) after signing in with `gh auth login`:

```powershell
gh api repos/Namans12/4K-Video-Comparator/contents/install.ps1 -H "Accept: application/vnd.github.raw" | Out-String | iex
```
</details>

<details>
<summary><b>Install by hand</b></summary>

Download every file from the [latest release](https://github.com/Namans12/4K-Video-Comparator/releases/latest) into one folder, open PowerShell in that folder and join the parts:

```powershell
cmd /c copy /b 4K-Video-Comparator-Setup.exe.part1+4K-Video-Comparator-Setup.exe.part2+4K-Video-Comparator-Setup.exe.part3 4K-Video-Comparator-Setup.exe
```

`Get-FileHash 4K-Video-Comparator-Setup.exe` must match the last line of `SHA256SUMS.txt`. Then double-click the setup.
</details>

> [!IMPORTANT]
> The app was built for and tested on one laptop with an **RTX 3050 Ti**. Other RTX 30 cards should work, newer and older ones are untested. Windows may warn about an unknown publisher, because the setup is not signed.

## Use it

1. Open the app and click **Start comparing**.
2. Add two or more versions of the same movie.
3. Choose **Quick** or **Full**, and the screen you will watch on.
4. Read the answer at the top. Everything below it explains why.

![The start screen](docs/images/start.png)

**Good to know:** scores compare the versions with each other, they are not a grade for the movie. When two files are nearly even, the app says so, and then your own eyes decide.

## Keep your settings, or remove the app

Your TV test and settings are in `%LOCALAPPDATA%\VideoComparator\suite`. They stay when you update or uninstall. To move them to a new computer, copy that folder and put it back before you first open the app.

To remove the app: **Windows Settings > Apps > 4K Video Comparator > Uninstall**. If "Python 3.11.9 (64-bit)" is still listed afterwards and you did not install it yourself, uninstall it too.

## For developers

| Folder | What is in it |
|---|---|
| [`engine/`](engine) | Python. Lines up and measures the videos, scores them, knows the devices. Start with [VIDEOSUITE.md](engine/VIDEOSUITE.md). |
| [`dashboard/`](dashboard) | The app you see: FastAPI backend and React screens. Start with [ARCHITECTURE.md](dashboard/docs/ARCHITECTURE.md). |
| [`install.ps1`](install.ps1) | The one-command download. |

How to run the tests, add a device or build a new setup file: [DEVELOPMENT.md](DEVELOPMENT.md).

## License

The app and its screens in `dashboard/` are under the [MIT License](dashboard/LICENSE). The engine in `engine/` is © Naman Shrimal, all rights reserved.

The setup file also contains software by others, listed in [THIRD_PARTY.md](THIRD_PARTY.md). One part, pyiqa, is for **non-commercial use only**, so the packaged app is too.
