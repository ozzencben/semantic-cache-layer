import asyncio
import time
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

BASE_URL = "http://localhost:8000"
ENDPOINT = f"{BASE_URL}/api/v1/generate"

QUERIES = [
    "How to configure CORS in FastAPI?",
    "FastAPI CORS setup tutorial",
    "What is Redis Vector Search?",
    "Explain Redis VSS and embedding search",
    "How to implement JWT authentication in Python?"
]


async def run_benchmark():
    console = Console()
    console.print(Panel.fit(
        "[bold cyan]Semantic Cache Microservice Latency Benchmark[/bold cyan]\n"
        "[dim]Testing vector similarity search via FastEmbed & Redis Stack[/dim]",
        border_style="cyan"
    ))

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            health = await client.get(f"{BASE_URL}/health")
            if health.status_code != 200:
                console.print("[bold red]Service health check failed. Ensure server is running on port 8000.[/bold red]")
                return
        except Exception as err:
            console.print(f"[bold red]Could not connect to {BASE_URL}. Is docker-compose up running?[/bold red]\n{err}")
            return

        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("#", style="dim", width=4)
        table.add_column("Prompt Text", style="bright_white", ratio=3)
        table.add_column("X-Cache", justify="center", ratio=1)
        table.add_column("Similarity", justify="right", ratio=1)
        table.add_column("Latency (ms)", justify="right", ratio=1)
        table.add_column("Response Excerpt", style="dim", ratio=3)

        hit_latencies = []
        miss_latencies = []

        for idx, prompt in enumerate(QUERIES, 1):
            start = time.perf_counter()
            resp = await client.post(ENDPOINT, json={"prompt": prompt})
            roundtrip_ms = (time.perf_counter() - start) * 1000.0

            if resp.status_code == 200:
                data = resp.json()
                x_cache_hdr = resp.headers.get("X-Cache", "UNKNOWN")
                x_latency_hdr = resp.headers.get("X-Latency-Ms", f"{roundtrip_ms:.2f}")

                is_hit = data.get("cached", False)
                similarity_str = f"{data.get('similarity'):.4f}" if data.get("similarity") is not None else "N/A"
                latency_val = float(x_latency_hdr)

                if is_hit:
                    hit_latencies.append(latency_val)
                    status_styled = f"[bold green]{x_cache_hdr}[/bold green]"
                else:
                    miss_latencies.append(latency_val)
                    status_styled = f"[bold yellow]{x_cache_hdr}[/bold yellow]"

                excerpt = data.get("response", "")[:45] + "..."

                table.add_row(
                    str(idx),
                    prompt,
                    status_styled,
                    similarity_str,
                    f"{latency_val:.2f} ms",
                    excerpt
                )
            else:
                table.add_row(str(idx), prompt, "[red]ERROR[/red]", "N/A", "N/A", f"HTTP {resp.status_code}")

            await asyncio.sleep(0.1)

        console.print(table)

        if hit_latencies and miss_latencies:
            avg_miss = sum(miss_latencies) / len(miss_latencies)
            avg_hit = sum(hit_latencies) / len(hit_latencies)
            speedup = avg_miss / avg_hit if avg_hit > 0 else 1.0

            console.print(Panel(
                f"[bold green]Performance Highlights:[/bold green]\n"
                f"• Average Cache MISS Latency: [yellow]{avg_miss:.2f} ms[/yellow]\n"
                f"• Average Cache HIT Latency:  [green]{avg_hit:.2f} ms[/green]\n"
                f"• Semantic Cache Speedup:     [bold cyan]{speedup:.1f}x faster[/bold cyan]",
                title="Benchmark Results",
                border_style="green"
            ))


if __name__ == "__main__":
    asyncio.run(run_benchmark())
