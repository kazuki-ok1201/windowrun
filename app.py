"""車窓ラン：スマホから遊べるように、Flask で web/index.html を配り、ngrok で https のURLを発行する。

使い方：
    python app.py
    → ターミナルに出たURL（https://〜.ngrok-free.app）をスマホで開く

https で開くので、スマホのブラウザでもカメラが使える。
pyngrok で ngrok を Python から動かしている。
"""

import os

from flask import Flask, send_from_directory
from pyngrok import ngrok

PORT = 5050  # macOS では 5000 番を AirPlay が使っていることがあるので避ける
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

app = Flask(__name__)


@app.route("/")
def index():
    # 配るのはゲームのページと、ホーム画面に追加したとき用の2つのファイルだけ。フォルダの中のほかのファイルは見せない
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/manifest.json")
def manifest():
    # ホーム画面に追加すると、アドレスバーなしの全画面・横向きで起動する設定
    return send_from_directory(WEB_DIR, "manifest.json", mimetype="application/manifest+json")


@app.route("/icon.png")
def icon():
    return send_from_directory(WEB_DIR, "icon.png")


def print_qr(url):
    """qrcode ライブラリが入っていれば、ターミナルにQRコードを出す（発表でスマホから読み取る用）。"""
    try:
        import qrcode
    except ImportError:
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.print_ascii(invert=True)


if __name__ == "__main__":
    # ngrok トンネルを開く
    public_url = ngrok.connect(PORT).public_url
    print()
    print("=" * 60)
    print(f"  スマホで開くURL: {public_url}")
    print("  （最初に ngrok の確認ページが出たら「Visit Site」を押す）")
    print("=" * 60)
    print_qr(public_url)
    print("終了するときは Ctrl+C")
    # ngrok で公開するので debug は付けない
    app.run(port=PORT)
