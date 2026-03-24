"""
config_server.py - 本地配置面板服务
运行：python scripts/config_server.py
浏览器打开：http://localhost:8765
改了就直接写入 config/ 文件，重启服务后生效
"""
import json
import os
import sys
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

import yaml

ROOT = Path(__file__).parent.parent
CONFIG_DIR = ROOT / "config"


def read_configs() -> dict:
    result = {}
    for name in ["models", "rag", "critic", "knowledge_base", "search"]:
        p = CONFIG_DIR / f"{name}.yaml"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                result[name] = yaml.safe_load(f) or {}
    return result


def write_config(name: str, data: dict):
    p = CONFIG_DIR / f"{name}.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False)


HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>FinHelper 配置面板</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,sans-serif;background:#f5f5f5;color:#1a1a1a}
.header{background:#fff;border-bottom:1px solid #e5e5e5;padding:16px 24px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.header h1{font-size:16px;font-weight:600}
.status{font-size:12px;padding:4px 12px;border-radius:20px;background:#E1F5EE;color:#0F6E56}
.status.saving{background:#FAEEDA;color:#854F0B}
.status.error{background:#FCEBEB;color:#A32D2D}
.main{padding:20px 24px;max-width:960px;margin:0 auto}
.tabs{display:flex;gap:4px;margin-bottom:16px;background:#fff;padding:6px;border-radius:10px;border:1px solid #e5e5e5}
.tab{padding:7px 16px;border-radius:7px;font-size:13px;cursor:pointer;border:none;background:none;color:#666;font-weight:500;transition:.15s}
.tab.active{background:#534AB7;color:#fff}
.panel{display:none}
.panel.active{display:block}
.card{background:#fff;border-radius:12px;padding:20px;border:1px solid #e5e5e5;margin-bottom:14px}
.card h2{font-size:13px;font-weight:600;color:#555;margin-bottom:16px}
.field{margin-bottom:14px}
.field label{display:flex;justify-content:space-between;font-size:12px;color:#666;margin-bottom:6px;font-weight:500}
.field label .val{color:#534AB7;font-weight:600}
input[type=range]{width:100%;accent-color:#534AB7;height:4px}
select,input[type=text],input[type=number]{width:100%;padding:8px 10px;border:1px solid #ddd;border-radius:7px;font-size:13px;background:#fafafa}
select:focus,input:focus{outline:none;border-color:#7F77DD}
.hint{font-size:11px;color:#aaa;margin-top:4px}
.save-btn{position:fixed;bottom:24px;right:24px;background:#534AB7;color:#fff;border:none;padding:12px 24px;border-radius:10px;font-size:14px;font-weight:500;cursor:pointer;box-shadow:0 4px 12px rgba(83,74,183,.3);transition:.15s}
.save-btn:hover{background:#3C3489}
.save-btn:active{transform:scale(.97)}
.restart-note{font-size:11px;color:#999;text-align:center;margin-top:6px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:10px;font-weight:600;margin-left:6px;vertical-align:middle}
.b-async{background:#E1F5EE;color:#0F6E56}
.b-sync{background:#F1EFE8;color:#5F5E5A}
</style>
</head>
<body>
<div class="header">
  <h1>FinHelper 配置面板</h1>
  <span class="status" id="status">已加载</span>
</div>
<div class="main">
<div class="tabs">
  <button class="tab active" onclick="showTab('models')">模型</button>
  <button class="tab" onclick="showTab('rag')">RAG</button>
  <button class="tab" onclick="showTab('critic')">Critic</button>
  <button class="tab" onclick="showTab('kb')">知识库</button>
  <button class="tab" onclick="showTab('search')">搜索</button>
</div>

<!-- 模型 -->
<div class="panel active" id="tab-models">
  <div class="card">
    <h2>默认模型 <span class="badge b-sync">所有任务默认使用</span></h2>
    <div class="field">
      <label>模型名称</label>
      <select id="default_model_name" onchange="autoUrl('default')">
        <option value="deepseek-chat">DeepSeek V3 (deepseek-chat)</option>
        <option value="deepseek-reasoner">DeepSeek R1 (deepseek-reasoner)</option>
        <option value="claude-sonnet-4-5">Claude Sonnet 4.5</option>
        <option value="claude-opus-4-5">Claude Opus 4.5</option>
        <option value="qwen2.5-72b-instruct">Qwen2.5-72B</option>
        <option value="gpt-4o">GPT-4o</option>
      </select>
    </div>
    <div class="field">
      <label>Base URL</label>
      <input type="text" id="default_base_url" value="https://api.deepseek.com">
    </div>
    <div class="grid2">
      <div class="field">
        <label>Max Tokens <span class="val" id="v_default_max_tokens">2048</span></label>
        <input type="range" min="512" max="8192" step="256" value="2048" id="default_max_tokens" oninput="sv(this,'v_default_max_tokens')">
      </div>
      <div class="field">
        <label>Timeout (s) <span class="val" id="v_default_timeout">30</span></label>
        <input type="range" min="10" max="120" step="5" value="30" id="default_timeout" oninput="sv(this,'v_default_timeout')">
      </div>
    </div>
  </div>
  <div class="card">
    <h2>Critic 模型 <span class="badge b-async">评分专用，推理更强</span></h2>
    <div class="field">
      <label>模型名称</label>
      <select id="critic_model_name" onchange="autoUrl('critic')">
        <option value="deepseek-reasoner">DeepSeek R1 (推荐)</option>
        <option value="deepseek-chat">DeepSeek V3</option>
        <option value="claude-sonnet-4-5">Claude Sonnet 4.5</option>
      </select>
    </div>
    <div class="field">
      <label>Base URL</label>
      <input type="text" id="critic_base_url" value="https://api.deepseek.com">
    </div>
  </div>
  <div class="card">
    <h2>各任务温度</h2>
    <div class="grid2">
      <div class="field">
        <label>分类任务（supervisor/calculate/ingest）<span class="val" id="v_t_classify">0.00</span></label>
        <input type="range" min="0" max="1" step="0.05" value="0" id="t_classify" oninput="sv(this,'v_t_classify',2)">
        <div class="hint">建议 0.0 — 确定性强</div>
      </div>
      <div class="field">
        <label>生成任务（rag/search）<span class="val" id="v_t_gen">0.10</span></label>
        <input type="range" min="0" max="1" step="0.05" value="0.1" id="t_gen" oninput="sv(this,'v_t_gen',2)">
      </div>
      <div class="field">
        <label>对话（chat）<span class="val" id="v_t_chat">0.70</span></label>
        <input type="range" min="0" max="1" step="0.05" value="0.7" id="t_chat" oninput="sv(this,'v_t_chat',2)">
        <div class="hint">建议 0.7 — 更自然</div>
      </div>
      <div class="field">
        <label>评分（critic）<span class="val" id="v_t_critic">0.00</span></label>
        <input type="range" min="0" max="1" step="0.05" value="0" id="t_critic" oninput="sv(this,'v_t_critic',2)">
        <div class="hint">建议 0.0 — 评分要稳定</div>
      </div>
    </div>
  </div>
</div>

<!-- RAG -->
<div class="panel" id="tab-rag">
  <div class="card">
    <h2>各文档类型 chunk_size</h2>
    <div class="field">
      <label>年报 / 财报 <span class="val" id="v_rag_annual">800</span></label>
      <input type="range" min="300" max="1200" step="100" value="800" id="rag_annual" oninput="sv(this,'v_rag_annual')">
      <div class="hint">数字密集，语义单元大，建议 700-900</div>
    </div>
    <div class="field">
      <label>基金说明书 <span class="val" id="v_rag_fund">500</span></label>
      <input type="range" min="200" max="800" step="50" value="500" id="rag_fund" oninput="sv(this,'v_rag_fund')">
      <div class="hint">条款短且独立，建议 400-600</div>
    </div>
    <div class="field">
      <label>监管文件 <span class="val" id="v_rag_reg">600</span></label>
      <input type="range" min="300" max="900" step="100" value="600" id="rag_reg" oninput="sv(this,'v_rag_reg')">
    </div>
    <div class="field">
      <label>网页 / 文本 <span class="val" id="v_rag_web">400</span></label>
      <input type="range" min="200" max="600" step="50" value="400" id="rag_web" oninput="sv(this,'v_rag_web')">
      <div class="hint">质量参差，chunk 小更安全</div>
    </div>
  </div>
  <div class="card">
    <h2>检索参数</h2>
    <div class="grid2">
      <div class="field">
        <label>top_k <span class="val" id="v_rag_topk">4</span></label>
        <input type="range" min="2" max="10" step="1" value="4" id="rag_topk" oninput="sv(this,'v_rag_topk')">
      </div>
      <div class="field">
        <label>ReRank 阈值 <span class="val" id="v_rag_rerank">0.30</span></label>
        <input type="range" min="0.1" max="0.9" step="0.05" value="0.3" id="rag_rerank" oninput="sv(this,'v_rag_rerank',2)">
      </div>
    </div>
  </div>
</div>

<!-- Critic -->
<div class="panel" id="tab-critic">
  <div class="card">
    <h2>评分设置</h2>
    <div class="field">
      <label>通过阈值 <span class="val" id="v_critic_thresh">0.70</span></label>
      <input type="range" min="0.5" max="0.95" step="0.05" value="0.7" id="critic_thresh" oninput="sv(this,'v_critic_thresh',2)">
      <div class="hint">低于此分触发重试，建议 0.65-0.75</div>
    </div>
    <div class="field">
      <label>最大重试次数 <span class="val" id="v_critic_retries">3</span></label>
      <input type="range" min="1" max="5" step="1" value="3" id="critic_retries" oninput="sv(this,'v_critic_retries')">
    </div>
  </div>
  <div class="card">
    <h2>评分权重（三项之和应等于 1.0）</h2>
    <div class="field">
      <label>accuracy（准确性）<span class="val" id="v_w_acc">0.50</span></label>
      <input type="range" min="0.1" max="0.8" step="0.05" value="0.5" id="w_acc" oninput="syncW()">
    </div>
    <div class="field">
      <label>completeness（完整性）<span class="val" id="v_w_comp">0.30</span></label>
      <input type="range" min="0.1" max="0.8" step="0.05" value="0.3" id="w_comp" oninput="syncW()">
    </div>
    <div class="field">
      <label>source_reliability（来源可信度）<span class="val" id="v_w_src">0.20</span></label>
      <input type="range" min="0.1" max="0.8" step="0.05" value="0.2" id="w_src" oninput="syncW()">
    </div>
    <div id="w_warn" style="font-size:12px;color:#A32D2D;display:none">⚠ 当前权重之和不等于 1.0，请调整</div>
  </div>
</div>

<!-- 知识库 -->
<div class="panel" id="tab-kb">
  <div class="card">
    <h2>数据管理策略</h2>
    <div class="field">
      <label>文档过期年限 <span class="val" id="v_kb_expiry">3年</span></label>
      <input type="range" min="1" max="10" step="1" value="3" id="kb_expiry" oninput="document.getElementById('v_kb_expiry').textContent=this.value+'年'">
    </div>
    <div class="field">
      <label>去重相似度阈值 <span class="val" id="v_kb_sim">0.95</span></label>
      <input type="range" min="0.8" max="0.99" step="0.01" value="0.95" id="kb_sim" oninput="sv(this,'v_kb_sim',2)">
      <div class="hint">超过此值视为重复，跳过入库</div>
    </div>
    <div class="field">
      <label>最小 chunk 长度（字符）<span class="val" id="v_kb_minlen">50</span></label>
      <input type="range" min="20" max="200" step="10" value="50" id="kb_minlen" oninput="sv(this,'v_kb_minlen')">
    </div>
  </div>
</div>

<!-- 搜索 -->
<div class="panel" id="tab-search">
  <div class="card">
    <h2>Tavily 搜索配置</h2>
    <div class="field">
      <label>最大结果数 <span class="val" id="v_search_max">5</span></label>
      <input type="range" min="1" max="10" step="1" value="5" id="search_max" oninput="sv(this,'v_search_max')">
    </div>
    <div class="field">
      <label>Redis 缓存时间 <span class="val" id="v_search_ttl">1h</span></label>
      <input type="range" min="300" max="86400" step="300" value="3600" id="search_ttl" oninput="fmtTtl(this)">
      <div class="hint">同样的查询在缓存期内不重复调用 API</div>
    </div>
    <div class="field">
      <label>搜索深度</label>
      <select id="search_depth">
        <option value="basic">basic（快，便宜）</option>
        <option value="advanced">advanced（慢，贵，结果更好）</option>
      </select>
    </div>
  </div>
</div>

</div>

<button class="save-btn" onclick="saveAll()">保存所有配置</button>

<script>
function sv(el, vid, dec=0) {
  document.getElementById(vid).textContent = dec ? parseFloat(el.value).toFixed(dec) : el.value;
}
function fmtTtl(el) {
  const s = parseInt(el.value);
  let t = s < 60 ? s+'s' : s < 3600 ? (s/60|0)+'min' : (s/3600|0)+'h';
  document.getElementById('v_search_ttl').textContent = t;
}
function showTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById('tab-'+name).classList.add('active');
}
function autoUrl(prefix) {
  const m = document.getElementById(prefix+'_model_name').value;
  const u = document.getElementById(prefix+'_base_url');
  if (m.startsWith('claude')) u.value = 'https://api.anthropic.com/v1';
  else if (m.startsWith('gpt')) u.value = 'https://api.openai.com/v1';
  else if (m.startsWith('qwen')) u.value = 'https://dashscope.aliyuncs.com/compatible-mode/v1';
  else u.value = 'https://api.deepseek.com';
}
function syncW() {
  const a=parseFloat(document.getElementById('w_acc').value);
  const c=parseFloat(document.getElementById('w_comp').value);
  const s=parseFloat(document.getElementById('w_src').value);
  document.getElementById('v_w_acc').textContent=a.toFixed(2);
  document.getElementById('v_w_comp').textContent=c.toFixed(2);
  document.getElementById('v_w_src').textContent=s.toFixed(2);
  document.getElementById('w_warn').style.display = Math.abs(a+c+s-1)>0.05?'block':'none';
}
function g(id){return document.getElementById(id).value;}
function gf(id){return parseFloat(g(id));}

function setStatus(msg, cls) {
  const el = document.getElementById('status');
  el.textContent = msg; el.className = 'status ' + (cls||'');
}

async function saveAll() {
  setStatus('保存中...', 'saving');
  const tc=gf('t_classify'), tg=gf('t_gen'), tch=gf('t_chat'), tcr=gf('t_critic');
  const payload = {
    models: {
      default: { provider:'deepseek', model_name:g('default_model_name'),
        base_url:g('default_base_url'), max_tokens:parseInt(g('default_max_tokens')),
        timeout:parseInt(g('default_timeout')) },
      critic: { provider:'deepseek', model_name:g('critic_model_name'),
        base_url:g('critic_base_url'), max_tokens:1024, timeout:60 },
      task_model_map: {
        supervisor:{model:'default',temperature:tc},
        rag:{model:'default',temperature:tg},
        calculate:{model:'default',temperature:tc},
        chat:{model:'default',temperature:tch},
        search:{model:'default',temperature:tg},
        critic:{model:'critic',temperature:tcr},
        ingest:{model:'default',temperature:tc},
      }
    },
    rag: {
      annual_report:{chunk_size:parseInt(g('rag_annual')),overlap:100,top_k:parseInt(g('rag_topk')),rerank_top_n:3,splitter:'recursive'},
      fund_prospectus:{chunk_size:parseInt(g('rag_fund')),overlap:50,top_k:parseInt(g('rag_topk')),rerank_top_n:2,splitter:'recursive'},
      regulation:{chunk_size:parseInt(g('rag_reg')),overlap:80,top_k:parseInt(g('rag_topk')),rerank_top_n:3,splitter:'recursive'},
      web_content:{chunk_size:parseInt(g('rag_web')),overlap:40,top_k:parseInt(g('rag_topk')),rerank_top_n:2,splitter:'recursive'},
      default:{chunk_size:500,overlap:50,top_k:4,rerank_top_n:2,splitter:'recursive'},
      rerank_model:'BAAI/bge-reranker-base', rerank_threshold:gf('rag_rerank'),
    },
    critic: {
      score_threshold:gf('critic_thresh'), max_retries:parseInt(g('critic_retries')),
      score_weights:{accuracy:gf('w_acc'),completeness:gf('w_comp'),source_reliability:gf('w_src')}
    },
    knowledge_base: {
      version:'auto', doc_expiry_years:parseInt(g('kb_expiry')),
      similarity_threshold:gf('kb_sim'), min_chunk_length:parseInt(g('kb_minlen')),
      incremental_update:true,
    },
    search: {
      provider:'tavily', max_results:parseInt(g('search_max')),
      cache_ttl_seconds:parseInt(g('search_ttl')), search_depth:g('search_depth'),
    }
  };
  try {
    const r = await fetch('/save', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d = await r.json();
    setStatus(d.ok ? '已保存 · 重启后生效' : '保存失败: '+d.error, d.ok?'':'error');
  } catch(e) { setStatus('保存失败: '+e.message, 'error'); }
}

// 加载当前配置
fetch('/config').then(r=>r.json()).then(d=>{
  try {
    const m=d.models||{}, def=m.default||{}, cr=m.critic||{}, tm=m.task_model_map||{};
    if(def.model_name) document.getElementById('default_model_name').value=def.model_name;
    if(def.base_url) document.getElementById('default_base_url').value=def.base_url;
    if(def.max_tokens){document.getElementById('default_max_tokens').value=def.max_tokens;document.getElementById('v_default_max_tokens').textContent=def.max_tokens;}
    if(cr.model_name) document.getElementById('critic_model_name').value=cr.model_name;
    const rag=d.rag||{};
    if(rag.annual_report){document.getElementById('rag_annual').value=rag.annual_report.chunk_size;document.getElementById('v_rag_annual').textContent=rag.annual_report.chunk_size;}
    if(rag.fund_prospectus){document.getElementById('rag_fund').value=rag.fund_prospectus.chunk_size;document.getElementById('v_rag_fund').textContent=rag.fund_prospectus.chunk_size;}
    const crit=d.critic||{};
    if(crit.score_threshold){document.getElementById('critic_thresh').value=crit.score_threshold;document.getElementById('v_critic_thresh').textContent=parseFloat(crit.score_threshold).toFixed(2);}
    setStatus('配置已加载');
  } catch(e){setStatus('加载失败','error');}
});
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 静默日志

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/config":
            self.send_json(read_configs())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/save":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            try:
                for key in ["models", "rag", "critic", "knowledge_base", "search"]:
                    if key in body:
                        write_config(key, body[key])
                self.send_json({"ok": True})
                print(f"配置已保存")
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)}, 500)


if __name__ == "__main__":
    port = 8765
    server = HTTPServer(("localhost", port), Handler)
    print(f"配置面板已启动：http://localhost:{port}")
    print("Ctrl+C 退出")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
