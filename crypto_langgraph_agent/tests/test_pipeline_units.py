"""Unit tests verifying BuyScore ranking, risk guard, 1-page PDF/HTML archiving, history.json, & local SMTP."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from agent.graph import deterministic_risk_node
from agent.reporting import (
    archive_latest_and_log_history,
    deliver_local_smtp_report,
    generate_pdf_report,
    generate_signals_chart,
)
from ml.ranking import score_and_rank_coins


class TestRankingArchivingAndLocalInbox(unittest.TestCase):
    def _sample_predictions(self) -> list[dict]:
        return [
            {
                "symbol": "SOL/USDT",
                "coin": "SOL",
                "price": 145.20,
                "change_24h_pct": 4.5,
                "raw_ml_action": "BUY",
                "final_action": "BUY",
                "p_sell": 0.10,
                "p_keep": 0.20,
                "p_buy": 0.70,
                "confidence": 0.70,
                "expected_return_24h": 3.20,
                "expected_volatility": 1.80,
                "rsi_14": 61.5,
                "macd_hist_norm": 0.18,
                "ema_9_ratio": 1.4,
                "ema_21_ratio": 2.3,
                "ema_50_ratio": 4.1,
                "bb_pband": 0.74,
                "atr_14_norm": 2.1,
                "volume_zscore": 1.6,
                "ret_1d": 4.5,
                "ret_3d": 7.2,
                "ret_7d": 11.0,
            },
            {
                "symbol": "BTC/USDT",
                "coin": "BTC",
                "price": 68400.0,
                "change_24h_pct": 2.1,
                "raw_ml_action": "BUY",
                "final_action": "BUY",
                "p_sell": 0.15,
                "p_keep": 0.25,
                "p_buy": 0.60,
                "confidence": 0.60,
                "expected_return_24h": 1.95,
                "expected_volatility": 1.40,
                "rsi_14": 58.0,
                "macd_hist_norm": 0.09,
                "ema_9_ratio": 0.8,
                "ema_21_ratio": 1.5,
                "ema_50_ratio": 2.8,
                "bb_pband": 0.65,
                "atr_14_norm": 1.5,
                "volume_zscore": 0.9,
                "ret_1d": 2.1,
                "ret_3d": 3.8,
                "ret_7d": 6.4,
            },
            {
                # Downgraded to KEEP because RSI > 75
                "symbol": "AVAX/USDT",
                "coin": "AVAX",
                "price": 28.5,
                "change_24h_pct": 8.9,
                "raw_ml_action": "BUY",
                "final_action": "BUY",
                "p_sell": 0.12,
                "p_keep": 0.22,
                "p_buy": 0.66,
                "confidence": 0.66,
                "expected_return_24h": 2.40,
                "expected_volatility": 2.50,
                "rsi_14": 78.4,
                "macd_hist_norm": 0.22,
                "ema_9_ratio": 3.1,
                "ema_21_ratio": 5.0,
                "ema_50_ratio": 8.2,
                "bb_pband": 0.98,
                "atr_14_norm": 3.2,
                "volume_zscore": 2.4,
                "ret_1d": 8.9,
                "ret_3d": 14.0,
                "ret_7d": 19.5,
            },
            {
                # Downgraded to KEEP because P(BUY) < 0.55
                "symbol": "ETH/USDT",
                "coin": "ETH",
                "price": 2650.0,
                "change_24h_pct": 0.8,
                "raw_ml_action": "BUY",
                "final_action": "BUY",
                "p_sell": 0.22,
                "p_keep": 0.28,
                "p_buy": 0.50,
                "confidence": 0.50,
                "expected_return_24h": 0.90,
                "expected_volatility": 1.60,
                "rsi_14": 53.0,
                "macd_hist_norm": 0.03,
                "ema_9_ratio": 0.3,
                "ema_21_ratio": 0.6,
                "ema_50_ratio": 1.0,
                "bb_pband": 0.55,
                "atr_14_norm": 1.8,
                "volume_zscore": 0.2,
                "ret_1d": 0.8,
                "ret_3d": 1.5,
                "ret_7d": 2.2,
            },
        ]

    def test_buy_scoring_and_symbolic_guard(self) -> None:
        preds = self._sample_predictions()
        scored, pre_buys = score_and_rank_coins(preds, action_key="raw_ml_action")
        self.assertEqual(len(pre_buys), 4)

        out_state = deterministic_risk_node({"ml_predictions": scored})
        final_buys = out_state["ranked_buys"]

        self.assertEqual([b["coin"] for b in final_buys], ["SOL", "BTC"])
        self.assertEqual([b["buy_rank_label"] for b in final_buys], ["#1", "#2"])
        self.assertTrue(final_buys[0]["buy_score"] > final_buys[1]["buy_score"])
        self.assertIn(final_buys[0]["buy_tier"], ("Strong Buy", "Moderate Buy"))

    def test_archiving_history_and_local_smtp_fallback(self) -> None:
        preds = self._sample_predictions()
        scored, _ = score_and_rank_coins(preds, action_key="raw_ml_action")
        guarded = deterministic_risk_node({"ml_predictions": scored})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            test_chart = tmp_dir / "latest_signals.png"
            test_pdf = tmp_dir / "crypto_brief_20261210_2200.pdf"

            generate_signals_chart(guarded["ml_predictions"], guarded["ranked_buys"], test_chart)
            mock_state = {
                "timestamp": "2026-12-10 22:00:00 +04",
                "market_data": {"exchange": "binance", "ml_metrics": {"oos_accuracy": 0.4414, "oos_f1_macro": 0.368}},
                "ml_predictions": guarded["ml_predictions"],
                "ranked_buys": guarded["ranked_buys"],
                "chart_path": str(test_chart),
                "llm_brief": {
                    "market_summary": "Bullish breakout led by SOL and BTC.",
                    "ranked_buy_rationale": [
                        {"rank": "#1", "coin": "SOL", "rationale": "Outranks #2 BTC on superior BuyScore.", "key_catalyst": "RSI 61.5"},
                        {"rank": "#2", "coin": "BTC", "rationale": "Steady trend above EMA(21).", "key_catalyst": "MACD +0.09%"},
                    ],
                    "sell_recommendations": [],
                    "keep_list": [{"coin": "AVAX", "note": "Downgraded due to RSI 78.4 > 75"}],
                    "daily_action_checklist": ["Buy #1 SOL", "Accumulate #2 BTC", "Hold AVAX"],
                    "risk_disclaimer": "Signals are probabilistic estimates, not guaranteed returns.",
                },
            }
            pdf_out, html_out, _ = generate_pdf_report(mock_state, test_pdf)
            self.assertTrue(pdf_out.is_file() and html_out.is_file())

            # Test non-blocking fallback when local SMTP port is closed
            prev_port = os.environ.get("SMTP_PORT")
            os.environ["SMTP_PORT"] = "59999"
            try:
                status_offline = deliver_local_smtp_report(
                    subject="Test Offline",
                    email_html="<html><body>Test</body></html>",
                    chart_path=test_chart,
                    pdf_path=pdf_out,
                )
            finally:
                if prev_port is None:
                    os.environ.pop("SMTP_PORT", None)
                else:
                    os.environ["SMTP_PORT"] = prev_port

            self.assertFalse(status_offline["sent"])
            self.assertEqual(
                status_offline["message"],
                "Saved locally to reports/LATEST_REPORT.pdf (local SMTP server offline)",
            )

            latest_pdf, latest_html, history_path = archive_latest_and_log_history(
                mock_state, pdf_out, html_out, status_offline
            )
            self.assertTrue(latest_pdf.is_file() and latest_html.is_file() and history_path.is_file())
            history_entries = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history_entries), 1)
            self.assertEqual(history_entries[0]["top_buy_pick"], "#1 SOL")
            self.assertIsNotNone(history_entries[0]["buy_score"])

    def test_zero_auth_local_smtp_delivery_with_mock_mailpit(self) -> None:
        """Verify smtplib delivers HTML + PDF with zero password when a local SMTP listener is up."""
        received_payloads: list[bytes] = []

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def _mini_smtp_server() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(b"220 localhost Mailpit Mock ESMTP\r\n")
                buf = b""
                in_data = False
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    if in_data:
                        if b"\r\n.\r\n" in buf:
                            received_payloads.append(buf)
                            conn.sendall(b"250 2.0.0 Ok: queued\r\n")
                            in_data = False
                            buf = b""
                    else:
                        while b"\r\n" in buf:
                            line, buf = buf.split(b"\r\n", 1)
                            cmd = line.upper()
                            if cmd.startswith((b"EHLO", b"HELO")):
                                conn.sendall(b"250-localhost\r\n250 SIZE 10485760\r\n")
                            elif cmd.startswith((b"MAIL FROM", b"RCPT TO")):
                                conn.sendall(b"250 2.1.0 Ok\r\n")
                            elif cmd.startswith(b"DATA"):
                                conn.sendall(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                                in_data = True
                                break
                            elif cmd.startswith(b"QUIT"):
                                conn.sendall(b"221 Bye\r\n")
                                return
                            else:
                                conn.sendall(b"250 Ok\r\n")

        t = threading.Thread(target=_mini_smtp_server, daemon=True)
        t.start()

        with tempfile.TemporaryDirectory() as tmp:
            pdf_p = Path(tmp) / "dummy.pdf"
            pdf_p.write_bytes(b"%PDF-1.4 mock")
            chart_p = Path(tmp) / "dummy.png"

            old_host, old_port = os.environ.get("SMTP_HOST"), os.environ.get("SMTP_PORT")
            os.environ["SMTP_HOST"] = "127.0.0.1"
            os.environ["SMTP_PORT"] = str(port)
            try:
                res = deliver_local_smtp_report("Brief Subject", "<h1>Brief</h1>", chart_p, pdf_p)
            finally:
                srv.close()
                if old_host is None:
                    os.environ.pop("SMTP_HOST", None)
                else:
                    os.environ["SMTP_HOST"] = old_host
                if old_port is None:
                    os.environ.pop("SMTP_PORT", None)
                else:
                    os.environ["SMTP_PORT"] = old_port

        t.join(timeout=2)
        self.assertTrue(res["sent"])
        self.assertTrue(len(received_payloads) == 1 and b"dummy.pdf" in received_payloads[0])


if __name__ == "__main__":
    unittest.main()
