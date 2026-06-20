# Deployment Guide

## Production Deployment

### Prerequisites

- AMD Instinct MI300X / MI250X / MI210 GPU(s)
- ROCm 6.0+ installed
- Docker 24.0+ with AMD GPU support
- Python 3.10+

### Docker Deployment (Recommended)

#### Single GPU

```bash
# Clone and build
git clone https://github.com/YOUR_USERNAME/rocm-llm-forge.git
cd rocm-llm-forge
docker compose up -d

# Verify
curl http://localhost:8000/health
```

#### Multi-GPU (4x MI300X)

Edit `docker-compose.yml`:
```yaml
services:
  rocm-llm-forge:
    # ... existing config ...
    environment:
      - HSA_OVERRIDE_GFX_VERSION=11.0.0
      - NCCL_COMM_ID=your-unique-id
    deploy:
      resources:
        reservations:
          devices:
            - driver: amdgpu
              count: 4
              capabilities: [gpu]
    command: >
      python3 -m rocm_llm_forge serve
        --model meta-llama/Llama-3-70B-Instruct
        --gpu-ids 0 1 2 3
        --tensor-parallel 4
        --host 0.0.0.0
        --port 8000
```

```bash
docker compose up -d
```

### Systemd Service

Create `/etc/systemd/system/rocm-llm-forge.service`:

```ini
[Unit]
Description=ROCm-LLM-Forge Inference Server
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=rocm-user
Group=video
WorkingDirectory=/opt/rocm-llm-forge
ExecStart=/usr/bin/python3 -m rocm_llm_forge serve \
    --model meta-llama/Llama-3-8B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --gpu-ids 0
Restart=always
RestartSec=10
Environment=HSA_OVERRIDE_GFX_VERSION=11.0.0
Environment=ROCm_LLAMA_PERF=1

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable rocm-llm-forge
sudo systemctl start rocm-llm-forge
```

### Load Balancer (nginx)

```nginx
upstream rocm_llm_forge {
    server 127.0.0.1:8000;
    # Add more instances for multi-GPU scaling
    # server 127.0.0.1:8001;
    # server 127.0.0.1:8002;
}

server {
    listen 80;
    server_name api.yourdomain.com;

    location / {
        proxy_pass http://rocm_llm_forge;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        
        # For streaming responses
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
    }

    location /health {
        proxy_pass http://rocm_llm_forge/health;
        access_log off;
    }
}
```

## Monitoring

### Prometheus + Grafana

1. Enable metrics in ROCm-LLM-Forge:
```bash
# Metrics available at http://localhost:9090/metrics
python -m rocm_llm_forge serve \
    --model meta-llama/Llama-3-8B-Instruct \
    --enable-metrics \
    --metrics-port 9090
```

2. Add to `prometheus.yml`:
```yaml
scrape_configs:
  - job_name: 'rocm-llm-forge'
    static_configs:
      - targets: ['localhost:9090']
    scrape_interval: 15s
```

3. Import Grafana dashboard (ID: 1860 for generic, or create custom)

### Key Metrics

- `rocm_llm_forge_requests_total`: Total requests processed
- `rocm_llm_forge_tokens_total`: Total tokens generated
- `rocm_llm_forge_latency_seconds`: Request latency histogram
- `rocm_llm_forge_throughput_tokens_per_sec`: Current throughput
- `rocm_llm_forge_gpu_memory_used_bytes`: GPU memory usage

## Scaling

### Horizontal Scaling

Run multiple instances behind a load balancer:

```bash
# Instance 1 (GPU 0)
python -m rocm_llm_forge serve --model ... --gpu-ids 0 --port 8000

# Instance 2 (GPU 1)
python -m rocm_llm_forge serve --model ... --gpu-ids 1 --port 8001

# Instance 3 (GPU 2)
python -m rocm_llm_forge serve --model ... --gpu-ids 2 --port 8002
```

### Vertical Scaling

Use tensor parallelism for single-model scaling:

```bash
# 4x GPU tensor parallel for 70B model
python -m rocm_llm_forge serve \
    --model meta-llama/Llama-3-70B-Instruct \
    --gpu-ids 0 1 2 3 \
    --tensor-parallel 4
```

## Security

### API Authentication

Add API key authentication:

```python
# In api_server.py
API_KEY = os.environ.get("ROCM_LLM_FORGE_API_KEY")

@app.before_request
def authenticate():
    if request.path.startswith("/v1/"):
        key = request.headers.get("Authorization", "").replace("Bearer ", "")
        if key != API_KEY:
            return jsonify({"error": "Unauthorized"}), 401
```

### Rate Limiting

```python
from flask_limiter import Limiter

limiter = Limiter(app, default_limits=["100 per minute"])

@app.route("/v1/chat/completions", methods=["POST"])
@limiter.limit("10 per second")
def chat_completions():
    # ...
```

### Network Security

```bash
# Firewall rules
sudo ufw allow 8000/tcp  # API port
sudo ufw deny 9090/tcp   # Metrics (internal only)

# SSL/TLS with Let's Encrypt
sudo certbot --nginx -d api.yourdomain.com
```

## Troubleshooting

### Common Issues

1. **"No AMD GPU detected"**
   ```bash
   # Check ROCm installation
   rocm-smi
   
   # Verify /dev/kfd exists
   ls -la /dev/kfd
   ```

2. **Out of memory**
   ```bash
   # Check GPU memory
   rocm-smi --showmeminfo vram
   
   # Reduce batch size or use quantization
   python -m rocm_llm_forge serve --model ... --quantization fp8
   ```

3. **Low throughput**
   ```bash
   # Check GPU utilization
   rocm-smi --showuse
   
   # Enable performance mode
   sudo rocm-smi --setperflevel high
   ```

### Logs

```bash
# View logs
docker logs -f rocm-llm-forge

# Debug logging
ROCM_LLAMA_LOG_LEVEL=debug python -m rocm_llm_forge serve ...
```

## Support

- GitHub Issues: https://github.com/YOUR_USERNAME/rocm-llm-forge/issues
- Documentation: https://github.com/YOUR_USERNAME/rocm-llm-forge/tree/main/docs
