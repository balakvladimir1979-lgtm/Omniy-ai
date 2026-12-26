package ai.omnia.mobile

import android.annotation.SuppressLint
import android.net.Uri
import android.os.Bundle
import android.webkit.CookieManager
import android.webkit.WebChromeClient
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
import android.app.AlertDialog
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var webView: WebView
    private var fileCallback: android.webkit.ValueCallback<Array<Uri>>? = null
    private var cameraUri: Uri? = null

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
                    return request.url.scheme != "https"
                }
            }
            webChromeClient = object : WebChromeClient() {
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
        }
        setContentView(webView)
        installBackNavigation()
        if (savedInstanceState == null) {
            webView.loadUrl("https://omnia-ai-mobile-production.up.railway.app")
        } else {
            webView.restoreState(savedInstanceState)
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
            text = "Добавить изображение"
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
        panel.addView(choiceButton("🖼  Выбрать из галереи") {
            dialog.dismiss()
            galleryPicker.launch(androidx.activity.result.PickVisualMediaRequest(
                ActivityResultContracts.PickVisualMedia.ImageOnly
            ))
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
        if (::webView.isInitialized) webView.destroy()
        super.onDestroy()
    }
}
