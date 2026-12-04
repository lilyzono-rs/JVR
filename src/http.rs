use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

pub struct HttpClient {
    timeout_secs: u64,
    cached: Option<(String, TcpStream)>,
}

impl HttpClient {
    pub fn new(timeout_secs: u64) -> Self {
        Self {
            timeout_secs,
            cached: None,
        }
    }

    pub fn post_json(
        &mut self,
        url: &str,
        api_key: Option<&str>,
        body: &[u8],
    ) -> Result<(u16, String)> {
        if let Some(parsed) = parse_plain_http_url(url) {
            return self.post_plain_http_keep_alive(&parsed, api_key, body);
        }
        post_via_curl_with_retry(url, api_key, body, self.timeout_secs, 3)
    }

    fn post_plain_http_keep_alive(
        &mut self,
        target: &ParsedHttpUrl,
        api_key: Option<&str>,
        body: &[u8],
    ) -> Result<(u16, String)> {
        for attempt in 0..2 {
            let need_connect = match &self.cached {
                Some((addr, _)) => addr != &target.addr,
                None => true,
            };
            if need_connect {
                let stream = TcpStream::connect(&target.addr)
                    .with_context(|| format!("Failed to connect to {}", target.addr))?;
                let timeout = Some(Duration::from_secs(self.timeout_secs));
                stream.set_read_timeout(timeout)?;
                stream.set_write_timeout(timeout)?;
                self.cached = Some((target.addr.clone(), stream));
            }

            let stream = &mut self.cached.as_mut().expect("connected").1;
            let mut req = format!(
                "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: {}\r\n",
                target.path,
                target.host_header,
                body.len()
            );
            if let Some(key) = api_key.filter(|k| !k.is_empty()) {
                req.push_str(&format!("Authorization: Bearer {key}\r\n"));
            }
            req.push_str("\r\n");

            if stream.write_all(req.as_bytes()).is_err() || stream.write_all(body).is_err() || stream.flush().is_err() {
                self.cached = None;
                if attempt == 0 {
                    continue;
                }
                bail!("Failed to write HTTP request to {}", target.addr);
            }

            match read_http_response(stream) {
                Ok((status, resp_body, close_conn)) => {
                    if close_conn {
                        self.cached = None;
                    }
                    return Ok((status, resp_body));
                }
                Err(err) => {
                    self.cached = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        unreachable!()
    }
}

struct ParsedHttpUrl {
    addr: String,
    host_header: String,
    path: String,
}

fn parse_plain_http_url(url: &str) -> Option<ParsedHttpUrl> {
    let rest = url.strip_prefix("http://")?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let addr = if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    Some(ParsedHttpUrl {
        addr,
        host_header: host_port.to_owned(),
        path: path.to_owned(),
    })
}

fn read_http_response(stream: &mut TcpStream) -> Result<(u16, String, bool)> {
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    ensure!(n > 0, "Server closed keep-alive connection before status line");

    let mut parts = status_line.split_whitespace();
    let _proto = parts.next().context("Missing HTTP version")?;
    let status_code: u16 = parts
        .next()
        .context("Missing HTTP status code")?
        .parse()
        .context("Invalid HTTP status code")?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut close_conn = status_line.starts_with("HTTP/1.0");

    loop {
        let mut line = String::new();
        let read_len = reader.read_line(&mut line)?;
        if read_len == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            let name_l = name.trim().to_ascii_lowercase();
            let val_t = val.trim();
            if name_l == "content-length" {
                content_length = val_t.parse::<usize>().ok();
            } else if name_l == "transfer-encoding" && val_t.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if name_l == "connection" {
                let vl = val_t.to_ascii_lowercase();
                if vl.contains("close") {
                    close_conn = true;
                } else if vl.contains("keep-alive") {
                    close_conn = false;
                }
            }
        }
    }

    let body_bytes = if chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        close_conn = true;
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        buf
    };

    let text = String::from_utf8(body_bytes).context("Non-UTF8 HTTP response body")?;
    Ok((status_code, text, close_conn))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line)?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16)
            .with_context(|| format!("Invalid chunked size line: {size_line:?}"))?;
        if size == 0 {
            loop {
                let mut trailer = String::new();
                let n = reader.read_line(&mut trailer)?;
                if n == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        let mut chunk = vec![0u8; size];
        reader.read_exact(&mut chunk)?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

fn post_via_curl_once(
    url: &str,
    api_key: Option<&str>,
    body: &[u8],
    timeout_secs: u64,
) -> Result<(u16, String)> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "-sS",
        "--max-time",
        &timeout_secs.to_string(),
        "-X",
        "POST",
        "-H",
        "Content-Type: application/json",
    ]);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {key}"));
    }
    cmd.args(["--data-binary", "@-", "-w", "\n%{http_code}", url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn {curl_bin} for {url}"))?;
    {
        let mut stdin = child.stdin.take().context("Missing stdin pipe")?;
        stdin.write_all(body)?;
    }
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "{curl_bin} failed for {url}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );

    let stdout_text = String::from_utf8(output.stdout).context("Non-UTF8 response from endpoint")?;
    let (resp_body, status_str) = stdout_text
        .rsplit_once('\n')
        .context("Missing HTTP status line from curl")?;
    let status_code: u16 = status_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid HTTP status code: {status_str}"))?;
    Ok((status_code, resp_body.to_owned()))
}

fn post_via_curl_with_retry(
    url: &str,
    api_key: Option<&str>,
    body: &[u8],
    timeout_secs: u64,
    max_attempts: usize,
) -> Result<(u16, String)> {
    let mut last_result = None;
    for attempt in 0..max_attempts {
        match post_via_curl_once(url, api_key, body, timeout_secs) {
            Ok((status, text)) => {
                if matches!(status, 429 | 502 | 503 | 504) && attempt + 1 < max_attempts {
                    thread::sleep(Duration::from_secs(1u64 << attempt));
                    last_result = Some(Ok((status, text)));
                    continue;
                }
                return Ok((status, text));
            }
            Err(err) => {
                if attempt + 1 < max_attempts {
                    thread::sleep(Duration::from_secs(1u64 << attempt));
                    last_result = Some(Err(err));
                    continue;
                }
                return Err(err);
            }
        }
    }
    last_result.expect("at least one attempt")
}
