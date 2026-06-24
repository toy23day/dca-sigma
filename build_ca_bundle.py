"""Windows Root 인증서 저장소를 certifi 묶음에 합쳐 combined_ca.pem을 생성.

사내/백신 보안 소프트웨어가 HTTPS를 가로채 자체 서명 인증서로 재서명하는 환경에서
curl_cffi(yfinance 내부 HTTP 클라이언트)가 그 인증서를 신뢰하지 못해 발생하는
SSL 오류를 해결하기 위함. Windows 표준 라이브러리(ssl)는 OS 인증서 저장소를
신뢰하므로 정상 동작하지만, curl_cffi는 자체 CA 묶음만 사용하기 때문에 별도로
Windows Root 저장소의 인증서를 추출해 합쳐줘야 한다.
"""
import shutil
from pathlib import Path

import certifi
import wincertstore

OUT_PATH = Path(__file__).parent / "combined_ca.pem"


def build():
    shutil.copy(certifi.where(), OUT_PATH)
    with open(OUT_PATH, "ab") as f:
        store = wincertstore.CertSystemStore("ROOT")
        try:
            for cert in store.itercerts(usage=wincertstore.SERVER_AUTH):
                f.write(cert.get_pem().encode())
        finally:
            store.close()
    print(f"CA bundle written to {OUT_PATH}")


if __name__ == "__main__":
    build()
