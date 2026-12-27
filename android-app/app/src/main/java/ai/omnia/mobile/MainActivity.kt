package ai.omnia.mobile

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.speech.RecognizerIntent
import android.webkit.JavascriptInterface
import android.net.Uri
import android.os.Bundle
import android.webkit.CookieManager
import android.webkit.WebChromeClient
import android.webkit.PermissionRequest
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.graphics.Color
import android.view.Gravity
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.core.content.ContextCompat
import org.json.JSONObject
import android.app.AlertDialog
import java.io.File

class MainActivity : ComponentActivity() {
    private val trustedHost = "omnia-ai-mobile-production.up.railway.app"
    private lateinit var webView: WebView
    private var fileCallback: android.webkit.ValueCallback<Array<Uri>>? = null
    private var cameraUri: Uri? = null
    private var pendingWebCameraRequest: PermissionRequest? = null

    private val galleryPicker = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) deliverFile(uri) else finishFileSelection(null)
    }

    private val cameraCapture = registerForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { saved ->
        val uri = cameraUri
        if (saved && uri != null) deliverFile(uri) else finishFileSelection(null)
    }

    private val documentPicker = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri -> if (uri != null) deliverFile(uri) else finishFileSelection(null) }

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        val request = pendingWebCameraRequest
        pendingWebCameraRequest = null
        if (request != null) {
            if (granted && isTrustedCameraRequest(request)) {
                request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
            } else {
                request.deny()
            }
        }
    }

    private val microphonePermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) launchSpeechRecognition()
        else notifyVoiceError("Разрешите доступ к микрофону в настройках Android.")
    }

    private val speechActivity = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val matches = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
        if (result.resultCode == RESULT_OK && !matches.isNullOrEmpty()) notifyVoiceResult(matches.first())
        else notifyVoiceError("Речь не распознана. Попробуйте ещё раз.")
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(16, 24, 39)
        window.navigationBarColor = Color.rgb(16, 24, 39)

        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = true
            settings.javaScriptCanOpenWindowsAutomatically = false
            settings.setSupportMultipleWindows(false)
            CookieManager.getInstance().setAcceptCookie(true)
            CookieManager.getInstance().setAcceptThirdPartyCookies(this, false)
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    if (request.url.scheme == "https" && request.url.host == trustedHost) return false
                    if (request.url.scheme == "https") {
                        startActivity(Intent(Intent.ACTION_VIEW, request.url))
                    }
                    return true
                }
            }
            webChromeClient = object : WebChromeClient() {
                override fun onPermissionRequest(request: PermissionRequest) {
                    runOnUiThread {
                        val cameraOnly = request.resources.isNotEmpty() &&
                            request.resources.all { it == PermissionRequest.RESOURCE_VIDEO_CAPTURE }
                        if (!isTrustedCameraRequest(request) || !cameraOnly) {
                            request.deny()
                        } else if (ContextCompat.checkSelfPermission(
                                this@MainActivity, Manifest.permission.CAMERA
                            ) == PackageManager.PERMISSION_GRANTED) {
                            request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
                        } else {
                            pendingWebCameraRequest?.deny()
                            pendingWebCameraRequest = request
                            cameraPermission.launch(Manifest.permission.CAMERA)
                        }
                    }
                }

                override fun onPermissionRequestCanceled(request: PermissionRequest) {
                    if (pendingWebCameraRequest === request) pendingWebCameraRequest = null
                }

                override fun onShowFileChooser(
                    webView: WebView,
                    callback: android.webkit.ValueCallback<Array<Uri>>,
                    params: FileChooserParams
                ): Boolean {
                    fileCallback?.onReceiveValue(null)
                    fileCallback = callback
                    showMediaChooser()
                    return true
                }
            }
            addJavascriptInterface(OmniaJavascriptBridge(), "OMNIA_NATIVE")
        }
        setContentView(webView)
        installBackNavigation()
        if (savedInstanceState == null) {
            webView.loadUrl("https://omnia-ai-mobile-production.up.railway.app")
        } else {
            webView.restoreState(savedInstanceState)
        }
    }

    private fun isTrustedCameraRequest(request: PermissionRequest): Boolean =
        request.origin.scheme == "https" && request.origin.host == trustedHost

    private inner class OmniaJavascriptBridge {
        @JavascriptInterface
        fun startVoiceInput() {
            runOnUiThread {
                if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.RECORD_AUDIO)
                    == PackageManager.PERMISSION_GRANTED) {
                    launchSpeechRecognition()
                } else {
                    microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                }
            }
        }
    }

    private fun launchSpeechRecognition() {
        try {
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ru-RU")
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "ru-RU")
                putExtra(RecognizerIntent.EXTRA_PROMPT, "Говорите — OMNIA преобразует речь в текст")
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            }
            speechActivity.launch(intent)
        } catch (_: Exception) {
            notifyVoiceError("На телефоне не найдено системное приложение распознавания речи.")
        }
    }

    private fun notifyVoiceResult(text: String) {
        if (::webView.isInitialized) {
            webView.post {
                webView.evaluateJavascript("window.omniaVoiceResult && window.omniaVoiceResult(${JSONObject.quote(text)})", null)
            }
        }
    }

    private fun notifyVoiceError(message: String) {
        if (::webView.isInitialized) {
            webView.post {
                webView.evaluateJavascript("window.omniaVoiceError && window.omniaVoiceError(${JSONObject.quote(message)})", null)
            }
        }
    }

    private fun showMediaChooser() {
        lateinit var dialog: AlertDialog
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(28, 24, 28, 20)
            setBackgroundColor(Color.rgb(20, 29, 45))
        }
        val heading = TextView(this).apply {
            text = "Фото, камера и файлы"
            textSize = 20f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER_VERTICAL
            setPadding(4, 4, 4, 18)
        }
        panel.addView(heading)
        panel.addView(choiceButton("📷  Сделать снимок") {
            dialog.dismiss()
            launchCamera()
        })
        panel.addView(choiceButton("🖼  Выбрать фото из галереи") {
            dialog.dismiss()
            galleryPicker.launch(androidx.activity.result.PickVisualMediaRequest(
                ActivityResultContracts.PickVisualMedia.ImageOnly
            ))
        })
        panel.addView(choiceButton("📎  Прикрепить документ или файл") {
            dialog.dismiss()
            documentPicker.launch(arrayOf("*/*"))
        })
        panel.addView(choiceButton("Отмена") {
            dialog.dismiss()
            finishFileSelection(null)
        })
        dialog = AlertDialog.Builder(this).create()
        dialog.setView(panel)
        dialog.setOnCancelListener { finishFileSelection(null) }
        dialog.show()
        dialog.window?.setBackgroundDrawableResource(android.R.color.transparent)
    }

    private fun choiceButton(label: String, action: () -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 16f
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.rgb(42, 55, 78))
            val params = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = 10 }
            layoutParams = params
            setOnClickListener { action() }
        }

    private fun launchCamera() {
        try {
            val dir = File(cacheDir, "omnia-captures").apply { mkdirs() }
            val file = File.createTempFile("omnia_", ".jpg", dir)
            cameraUri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            cameraCapture.launch(cameraUri!!)
        } catch (_: Exception) {
            finishFileSelection(null)
            AlertDialog.Builder(this)
                .setMessage("Не удалось открыть камеру. Проверьте, доступна ли камера на телефоне.")
                .setPositiveButton("OK", null)
                .show()
        }
    }

    private fun deliverFile(uri: Uri) {
        finishFileSelection(arrayOf(uri))
    }

    private fun finishFileSelection(result: Array<Uri>?) {
        fileCallback?.onReceiveValue(result)
        fileCallback = null
    }

    override fun onSaveInstanceState(outState: Bundle) {
        webView.saveState(outState)
        super.onSaveInstanceState(outState)
    }

    private fun installBackNavigation() {
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (::webView.isInitialized && webView.canGoBack()) webView.goBack()
                else finish()
            }
        })
    }

    override fun onDestroy() {
        fileCallback?.onReceiveValue(null)
        fileCallback = null
        pendingWebCameraRequest?.deny()
        pendingWebCameraRequest = null
        if (::webView.isInitialized) webView.destroy()
        super.onDestroy()
    }
}
