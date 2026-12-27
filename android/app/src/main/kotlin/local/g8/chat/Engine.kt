package local.g8.chat

import android.app.Application
import android.os.Handler
import android.os.Looper
import kotlin.concurrent.thread

class App : Application() {
    override fun onCreate() {
        super.onCreate()
        Engine.start()
    }
}

object Engine {
    interface Listener {
        fun onText(text: String)
        fun onDone(tokens: Int, firstSeconds: Float, tokensPerSecond: Float)
        fun onError(message: String)
    }

    var listener: Listener? = null
    private val ui = Handler(Looper.getMainLooper())

    private const val DIR = "/data/local/tmp/g8"

    fun start() {
        System.loadLibrary("g8")
        thread(name = "engine") { loop("$DIR/qwen3b.g8", "$DIR/qwen.tok") }
    }

    fun ask(question: String) = send(question.toByteArray())

    external fun stop()

    external fun reset()

    private external fun loop(model: String, tokenizer: String)
    private external fun send(text: ByteArray)

    private fun onText(utf8: ByteArray) {
        val text = String(utf8)
        ui.post { listener?.onText(text) }
    }

    private fun onDone(tokens: Int, firstSeconds: Float, tokensPerSecond: Float) {
        ui.post { listener?.onDone(tokens, firstSeconds, tokensPerSecond) }
    }

    private fun onError(utf8: ByteArray) {
        val message = String(utf8)
        ui.post { listener?.onError(message) }
    }
}
