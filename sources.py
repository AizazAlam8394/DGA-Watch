"""Domain sources for the dashboard: live Scapy sniffing and replay/mock streams.

Every source runs in a background thread and pushes domain strings into a queue.
The dashboard drains the queue, so the UI never blocks on the network.
"""
import queue
import random
import threading
import time

IGNORED_SUFFIXES = (".arpa", ".local", ".lan", ".home", ".internal", ".localdomain")


def clean_domain(name: str):
    d = (name or "").strip().strip(".").lower()
    if not d or "." not in d or len(d) > 253 or d.endswith(IGNORED_SUFFIXES):
        return None
    return d


def parse_domain_text(text: str) -> list:
    """One domain per line; '#' comments and CSV (domain in first column) are allowed."""
    out = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line:
            d = clean_domain(line.split(",")[0].strip().strip('"'))
            if d:
                out.append(d)
    return out


class DomainSource:
    kind = "base"
    dedupe = False  # live traffic repeats names a lot; replay does not need dedupe

    def __init__(self):
        self.queue = queue.Queue(maxsize=5000)
        self._stop = threading.Event()
        self._thread = None
        self.error = None
        self.emitted = 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self.error = None
        self._thread = threading.Thread(target=self._guard, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _guard(self):
        try:
            self._run()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _emit(self, domain: str):
        d = clean_domain(domain)
        if d is None:
            return
        try:
            self.queue.put_nowait(d)
            self.emitted += 1
        except queue.Full:
            pass  # drop under overload rather than freezing the UI

    def drain(self, limit: int = 40) -> list:
        out = []
        while len(out) < limit:
            try:
                out.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return out

    def _run(self):
        raise NotImplementedError


class ReplaySource(DomainSource):
    """Replays a saved domain list at a fixed rate (also used for the mock stream)."""
    kind = "replay"

    def __init__(self, domains, rate=3.0, loop=True, shuffle=False):
        super().__init__()
        self.domains = list(domains)
        self.rate = max(0.1, float(rate))
        self.loop = loop
        self.shuffle = shuffle

    def _run(self):
        if not self.domains:
            self.error = "The replay list is empty. Upload a file with one domain per line."
            return
        while not self._stop.is_set():
            items = self.domains[:]
            if self.shuffle:
                random.shuffle(items)
            for d in items:
                if self._stop.is_set():
                    return
                self._emit(d)
                time.sleep(1.0 / self.rate)
            if not self.loop:
                return


class SnifferSource(DomainSource):
    """Captures DNS queries (UDP port 53) with Scapy. Needs admin/root rights,
    plus Npcap on Windows (https://npcap.com, tick 'WinPcap API-compatible mode')."""
    kind = "live"
    dedupe = True

    HINT = ("Live sniffing needs administrator/root rights (run the terminal as Administrator "
            "on Windows, or use sudo on Linux/macOS) and Npcap on Windows. "
            "Switch the source to 'Replay file' if this cannot be fixed before the demo.")

    def __init__(self, iface=None):
        super().__init__()
        self.iface = iface or None

    def _run(self):
        try:
            from scapy.all import DNS, DNSQR, AsyncSniffer
        except Exception as exc:
            self.error = f"Scapy could not be loaded ({exc}). {self.HINT}"
            return

        def on_packet(pkt):
            if pkt.haslayer(DNS) and pkt.haslayer(DNSQR) and pkt[DNS].qr == 0:
                q = pkt[DNSQR].qname
                self._emit(q.decode(errors="ignore") if isinstance(q, bytes) else str(q))

        sniffer = AsyncSniffer(filter="udp port 53", prn=on_packet, store=False,
                               iface=self.iface)
        sniffer.start()
        time.sleep(0.7)  # give it a moment to fail on missing permissions/driver
        if getattr(sniffer, "exception", None) is not None or not sniffer.running:
            exc = getattr(sniffer, "exception", None)
            self.error = f"Could not start capture ({exc or 'no reason given'}). {self.HINT}"
            return
        try:
            while not self._stop.is_set():
                if getattr(sniffer, "exception", None) is not None:
                    self.error = f"Capture stopped ({sniffer.exception}). {self.HINT}"
                    return
                time.sleep(0.3)
        finally:
            try:
                if sniffer.running:
                    sniffer.stop()
            except Exception:
                pass
