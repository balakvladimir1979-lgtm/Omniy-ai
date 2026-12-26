# OMNIA AI Android shell

This native Android wrapper opens the production OMNIA HTTPS app in a WebView and intercepts image attachment requests. The single native media chooser offers **Take a photo** and **Choose from gallery**; gallery selection uses AndroidX Photo Picker (with its supported system fallback), and camera capture uses the system camera app with a private FileProvider output URI.

The camera action is presented in OMNIA's native media chooser rather than injected into Google's system Photo Picker UI. Android does not expose a portable API for third-party apps to add a camera tile inside that system-owned picker.

## Build

The GitHub Actions workflow `.github/workflows/android-apk.yml` builds a debug APK and uploads it as an artifact. Open the workflow run and download `omnia-android-debug-apk`. Install the APK on the phone and allow installation from that source when Android asks.

Minimum Android version: Android 8.0 (API 26). The app requires network access; OMNIA sign-in and AI requests continue to use the existing Railway backend.
