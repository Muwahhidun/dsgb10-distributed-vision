//! Shared input boundary for native images and clips. Never key the KV cache by URL.
//! Address filters and CA loading adapted from Jason RC2 (5e36107b), frontend/src/vision.rs.
//! See engine/vision/LICENSE.jason. Hyper handles framing. Each hop uses a fresh pinned socket.
use axum::body::Bytes;
use base64::{engine::general_purpose::STANDARD, Engine};
use http_body_util::{BodyExt, Empty};
use hyper::{header, Request};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{Arc, OnceLock},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    net::TcpStream,
    sync::Semaphore,
};
use tokio_rustls::{
    rustls::{pki_types::ServerName, ClientConfig, RootCertStore},
    TlsConnector,
};
use url::{Host, Position, Url};

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Image,
    Video,
}

impl Kind {
    fn limit(self) -> usize {
        match self {
            Self::Image => 32 << 20,
            Self::Video => 128 << 20,
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Image => "data:image/",
            Self::Video => "data:video/",
        }
    }

    pub(crate) async fn load(self, record: &Value) -> Result<Vec<u8>, String> {
        let source = record
            .get("source")
            .filter(|s| s.is_object())
            .unwrap_or(record);
        let limit = self.limit();
        let data = match source.get("data").and_then(Value::as_str) {
            Some(data) => data,
            None => {
                let url = source
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or("missing URL or data")?;
                if !url.starts_with("data:") {
                    static FETCH: Semaphore = Semaphore::const_new(4);
                    if url.len() > 16384 {
                        return Err("media URL too long".into());
                    }
                    return tokio::time::timeout(Duration::from_secs(20), async {
                        let _permit = FETCH.acquire().await.map_err(|_| "media fetch disabled")?;
                        download(url, limit).await
                    })
                    .await
                    .map_err(|_| "media fetch timed out")?;
                }
                let (header, data) = url.split_once(',').ok_or("invalid data URL")?;
                if !header.starts_with(self.prefix()) || !header.ends_with(";base64") {
                    return Err("wrong media type or encoding".into());
                }
                data
            }
        };
        if data.is_empty() || data.len() > limit.div_ceil(3) * 4 {
            return Err("empty or oversized media".into());
        }
        let data = data.to_owned();
        tokio::task::spawn_blocking(move || {
            let bytes = STANDARD.decode(data).map_err(|_| "invalid base64")?;
            if bytes.len() > limit {
                return Err("media size limit exceeded".into());
            }
            Ok(bytes)
        })
        .await
        .map_err(|_| "media decode failed")?
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let x = u32::from_be_bytes(ip.octets());
    let octet = x >> 24;
    !(octet == 0
        || octet == 10
        || octet == 127
        || (x & 0xffff_0000) == 0xa9fe_0000 // 169.254.0.0/16 link-local
        || (x & 0xffc0_0000) == 0x6440_0000 // 100.64.0.0/10 shared
        || (x & 0xfff0_0000) == 0xac10_0000 // 172.16.0.0/12 private
        || (x & 0xffff_0000) == 0xc0a8_0000 // 192.168.0.0/16 private
        || (x & 0xfffe_0000) == 0xc612_0000 // 198.18.0.0/15 benchmarking
        || (x & 0xffff_ff00) == 0xc000_0000 // 192.0.0.0/24 protocol assignments
        || (x & 0xffff_ff00) == 0xc000_0200 // 192.0.2.0/24 documentation
        || (x & 0xffff_ff00) == 0xc058_6300 // 192.88.99.0/24 deprecated relay
        || (x & 0xffff_ff00) == 0xc633_6400 // 198.51.100.0/24 documentation
        || (x & 0xffff_ff00) == 0xcb00_7100 // 203.0.113.0/24 documentation
        || x >= 0xe000_0000) // multicast (224/4), reserved (240/4), broadcast
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    // Only global unicast. Exclude transition ranges and reserved prefixes.
    let [a, b, ..] = ip.segments();
    (a & 0xe000) == 0x2000
        && a != 0x2002
        && !(a == 0x2001 && (b < 0x200 || b == 0xdb8))
        && !(a == 0x3fff && b < 0x1000)
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => is_public_v6(v6),
    }
}

fn tls_client_config() -> Result<Arc<ClientConfig>, String> {
    static CONFIG: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();
    let result = CONFIG.get_or_init(|| {
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(file) = std::env::var("SSL_CERT_FILE") {
            if !file.is_empty() {
                files.push(file.into());
            }
        }
        for path in [
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/cert.pem",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        ] {
            if std::path::Path::new(path).exists() {
                files.push(path.into());
            }
        }
        let mut roots = RootCertStore::empty();
        let mut added = 0usize;
        for file in files {
            let Ok(pem) = std::fs::read(&file) else {
                continue;
            };
            let mut reader = std::io::Cursor::new(pem.as_slice());
            let certs: Vec<_> = rustls_pemfile::certs(&mut reader)
                .filter_map(Result::ok)
                .collect();
            let (valid, _) = roots.add_parsable_certificates(certs);
            added += valid;
        }
        if added == 0 {
            return Err("no trusted CA certificates found for media fetching".into());
        }
        let provider = tokio_rustls::rustls::crypto::aws_lc_rs::default_provider();
        let config = ClientConfig::builder_with_provider(Arc::new(provider))
            .with_safe_default_protocol_versions()
            .map_err(|_| "media TLS configuration failed")?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok::<_, String>(Arc::new(config))
    });
    result.clone()
}

enum Reply {
    Bytes(Vec<u8>),
    Redirect(Url),
}

fn check_url(url: &Url) -> Result<(), String> {
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port_or_known_default() == Some(0)
        || url.host().is_none()
    {
        return Err("expected a public HTTP(S) URL without credentials".into());
    }
    Ok(())
}

async fn destination(url: &Url) -> Result<Vec<SocketAddr>, String> {
    check_url(url)?;
    let port = url.port_or_known_default().ok_or("missing port")?;
    let addresses: Vec<_> = match url.host().ok_or("missing host")? {
        Host::Domain(name) => tokio::net::lookup_host((name, port))
            .await
            .map_err(|_| "media DNS lookup failed")?
            .collect(),
        Host::Ipv4(ip) => vec![SocketAddr::new(ip.into(), port)],
        Host::Ipv6(ip) => vec![SocketAddr::new(ip.into(), port)],
    };
    if addresses.is_empty() || addresses.iter().any(|a| !is_public_ip(a.ip())) {
        return Err("only public media addresses are allowed".into());
    }
    Ok(addresses)
}

async fn download(raw: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut url = Url::parse(raw).map_err(|_| "invalid media URL")?;
    for _ in 0..=5 {
        let addresses = destination(&url).await?;
        let socket = TcpStream::connect(&addresses[..])
            .await
            .map_err(|_| "media connection failed")?;
        let reply = if url.scheme() == "https" {
            let name = match url.host().ok_or("missing host")? {
                Host::Domain(domain) => {
                    ServerName::try_from(domain.to_owned()).map_err(|_| "invalid TLS host")?
                }
                Host::Ipv4(ip) => ServerName::IpAddress(ip.into()),
                Host::Ipv6(ip) => ServerName::IpAddress(ip.into()),
            };
            let tls = TlsConnector::from(tls_client_config()?)
                .connect(name, socket)
                .await
                .map_err(|_| "media TLS failed")?;
            get(tls, &url, limit).await?
        } else {
            get(socket, &url, limit).await?
        };
        match reply {
            Reply::Bytes(bytes) => return Ok(bytes),
            Reply::Redirect(next) => url = next,
        }
    }
    Err("too many media redirects".into())
}

async fn get<S: AsyncRead + AsyncWrite + Unpin + Send + 'static>(
    io: S,
    url: &Url,
    limit: usize,
) -> Result<Reply, String> {
    let (mut client, conn) = hyper::client::conn::http1::handshake(TokioIo::new(io))
        .await
        .map_err(|_| "media handshake failed")?;
    let req = Request::get(&url[Position::BeforePath..Position::AfterQuery])
        .header(
            header::HOST,
            &url[Position::BeforeHost..Position::AfterPort],
        )
        .header(header::CONNECTION, "close")
        .header(header::ACCEPT_ENCODING, "identity")
        .header(header::USER_AGENT, "dsfront/1")
        .body(Empty::<Bytes>::new())
        .map_err(|_| "invalid media request")?;
    let receive = async move {
        let response = client
            .send_request(req)
            .await
            .map_err(|_| "media request failed")?;
        let headers = response.headers();
        match response.status().as_u16() {
            301 | 302 | 303 | 307 | 308 => {
                let loc = headers
                    .get(header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or("invalid media redirect")?;
                let next = url.join(loc).map_err(|_| "invalid media redirect")?;
                check_url(&next)?;
                if url.scheme() == "https" && next.scheme() != "https" {
                    return Err("insecure media redirect".into());
                }
                return Ok(Reply::Redirect(next));
            }
            200 => (),
            code => return Err(format!("media server returned HTTP {code}")),
        }
        if headers
            .get(header::CONTENT_ENCODING)
            .is_some_and(|v| !v.as_bytes().eq_ignore_ascii_case(b"identity"))
        {
            return Err("unsupported media encoding".into());
        }
        let mut body = response.into_body();
        if hyper::body::Body::size_hint(&body).lower() > limit as u64 {
            return Err("media size limit exceeded".into());
        }
        let mut bytes = Vec::new();
        while let Some(frame) = body.frame().await {
            if let Ok(chunk) = frame.map_err(|_| "incomplete media response")?.into_data() {
                if chunk.len() > limit - bytes.len() {
                    return Err("media size limit exceeded".into());
                }
                bytes.extend_from_slice(&chunk);
            }
        }
        if bytes.is_empty() {
            return Err("empty media".into());
        }
        Ok(Reply::Bytes(bytes))
    };
    // Drive both futures in scope. Cancellation closes the connection immediately.
    tokio::pin!(receive);
    tokio::select! { result=&mut receive=>result, _=conn=>receive.await }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn private_targets_are_rejected_before_connection() {
        for raw in [
            "file:///tmp/image",
            "ftp://example.org/a",
            "http://user:pw@example.org/",
            "http://127.0.0.1/",
            "http://[::1]/",
            "http://[::ffff:192.168.1.1]/",
            "https://169.254.169.254/",
            "http://10.2.3.4/",
            "https://[fc00::1]/",
            "http://100.64.1.1/",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(destination(&url).await.is_err(), "{raw}");
        }
        let url = Url::parse("https://1.1.1.1/test").unwrap();
        assert_eq!(destination(&url).await.unwrap()[0].port(), 443);
    }

    async fn response(raw: &[u8], limit: usize) -> Result<Reply, String> {
        let (client, mut peer) = tokio::io::duplex(2048);
        let fixture = async {
            let mut request = [0; 1024];
            let n = peer.read(&mut request).await.unwrap();
            let text = std::str::from_utf8(&request[..n]).unwrap().to_lowercase();
            assert!(text.starts_with("get /a?q=1 http/1.1\r\n"));
            assert!(text.contains("host: example.org:8443\r\n"));
            assert!(!text.contains("authorization") && !text.contains("cookie"));
            peer.write_all(raw).await.unwrap();
            peer.shutdown().await.unwrap();
        };
        let url = Url::parse("https://example.org:8443/a?q=1#fragment").unwrap();
        tokio::join!(get(client, &url, limit), fixture).0
    }

    #[tokio::test]
    async fn framing_and_limits() {
        let body = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n";
        assert!(matches!(response(body,3).await,Ok(Reply::Bytes(b)) if b==b"abc"));
        assert!(response(body, 2).await.is_err());
        assert!(
            response(b"HTTP/1.1 200 OK\r\nContent-Length: 99\r\n\r\nabc", 3)
                .await
                .is_err()
        );
        assert!(
            response(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nabc", 4)
                .await
                .is_err()
        );
        assert!(response(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", 4)
            .await
            .is_err());
        assert!(response(b"HTTP/1.1 403 Forbidden\r\n\r\n", 4)
            .await
            .is_err());
    }

    #[tokio::test]
    async fn redirects_rechecked() {
        let fixture = b"HTTP/1.1 302 Found\r\nLocation: https://127.0.0.1/\r\n\r\n";
        let Ok(Reply::Redirect(next)) = response(fixture, 4).await else {
            panic!()
        };
        assert!(destination(&next).await.is_err());
        assert!(response(
            b"HTTP/1.1 301 Moved\r\nLocation: http://example.org/\r\n\r\n",
            4
        )
        .await
        .is_err());
        assert!(
            matches!(response(b"HTTP/1.1 302 Found\r\nLocation: /asset\r\n\r\n",4).await,Ok(Reply::Redirect(next)) if next.as_str()=="https://example.org:8443/asset")
        );
    }

    #[tokio::test]
    async fn media_inputs() {
        let record = json!({"source":{"url":"data:video/mp4;base64,QQ=="}});
        assert_eq!(Kind::Video.load(&record).await.unwrap(), b"A");
        assert!(Kind::Image.load(&record).await.is_err());
        assert!(Kind::Video.load(&json!({"data":""})).await.is_err());
        assert!(Kind::Image
            .load(&json!({"url":"file:///tmp/pic"}))
            .await
            .is_err());
    }
}
