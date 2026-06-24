"""下载噪声到 data/noise/。主用 NOISEX-92 工厂噪声 factory1/factory2（车间地板录音），
附 babble（多人说话，贴合车间多说话人）与 white（控制对照）。
源：github.com/speechdnn/Noises（NoiseX-92 文件夹）。NoiseBank 加载时再统一重采样到 16k。
注意：NAS 上 raw.githubusercontent.com 直连被墙，须走本地代理 127.0.0.1:7890。
"""
import os
import urllib.request
import config

BASE = "https://raw.githubusercontent.com/speechdnn/Noises/master/NoiseX-92"
PROXY = os.environ.get("NVG_PROXY", "http://127.0.0.1:7890")
# factory1/2=车间噪声(主); babble=多人说话(车间多说话人); white=控制对照
WANT = ["factory1.wav", "factory2.wav", "babble.wav", "white.wav"]
_opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
urllib.request.install_opener(_opener)


def main():
    os.makedirs(config.NOISE_DIR, exist_ok=True)
    for fn in WANT:
        dst = os.path.join(config.NOISE_DIR, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            print("已存在:", fn)
            continue
        url = f"{BASE}/{fn}"
        print("下载:", url)
        urllib.request.urlretrieve(url, dst)
        print("  ->", dst, os.path.getsize(dst), "bytes")
    print("NOISE_PREP_DONE; 文件:", os.listdir(config.NOISE_DIR))


if __name__ == "__main__":
    main()
