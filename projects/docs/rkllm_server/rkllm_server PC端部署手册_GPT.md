# Open WebUI 对接 RK3576 RKLLM Server 部署指南

## 一、环境说明

### PC（Windows）

- Docker Desktop
- Open WebUI（Docker）
- 浏览器

### 开发板

- RK3576
- Linux
- RKLLM Runtime
- RKLLM Server（OpenAI API兼容）
- Qwen2.5-1.5B-Instruct\_W8A8\_RK3576.rkllm

网络：

```
Windows
200.200.200.67

        │
        │ HTTP(OpenAI API)
        │
RK3576
200.200.200.192
```

***

# 二、安装 Docker Desktop

安装 Docker Desktop。

验证：

```powershell
docker --version
docker ps
```

如果输出正常即可。

***

# 三、下载 Open WebUI 镜像

推荐官方镜像：

```powershell
docker pull ghcr.io/open-webui/open-webui:latest
```

也可以使用：

```powershell
docker pull openwebui/open-webui:latest
```

查看镜像：

```powershell
docker images
```

***

# 四、启动 Open WebUI

推荐命令：

```powershell
docker run -d ^
  --name open-webui ^
  -p 3000:8080 ^
  -v open-webui:/app/backend/data ^
  ghcr.io/open-webui/open-webui:latest

PS C:\Users\Administrator> docker run -d --name open-webui -p 3000:8080 openwebui/open-webui:latest
0928ddd89d79a58af34ddd13a2500bc1b511bcd9017cc956a8e70a471c8fdc9f

```

Linux：

```bash
docker run -d \
  --name open-webui \
  -p 3000:8080 \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:latest
```

***

# 五、确认容器正常运行

查看容器：

```powershell
docker ps
```

正常应看到：

```
PORTS

0.0.0.0:3000->8080/tcp
```

```powershell
PS C:\Users\Administrator> docker ps
CONTAINER ID   IMAGE                         COMMAND           CREATED          STATUS                             PORTS                                         NAMES
0928ddd89d79   openwebui/open-webui:latest   "bash start.sh"   13 seconds ago   Up 11 seconds (health: starting)   0.0.0.0:3000->8080/tcp, [::]:3000->8080/tcp   open-webui
```

**注意：**

如果看到

```
8080/tcp
```

说明没有做端口映射。

必须删除重新创建。

删除：

```powershell
docker rm -f open-webui
```

重新运行即可。

***

# 六、查看启动日志

```powershell
docker logs open-webui
```

第一次启动会下载 Embedding 模型，例如：

```
sentence-transformers/all-MiniLM-L6-v2
```

耐心等待即可。

正常结束会看到：

```
Scheduler worker started
```

说明启动成功。

***

# 七、浏览器访问

打开：

```
http://localhost:3000
```

或者

```
http://200.200.200.67:3000
```

首次进入需要注册管理员账号。

注：得等一会才会进入Open webUI页面

***

# 八、开发板启动 RKLLM Server

确认 Server 已启动，例如：

```
http://200.200.200.192:8080
```

建议先验证：

```
GET /v1/models
```

例如：

```bash
curl http://200.200.200.192:8080/v1/models
```

返回：

```json
{
  "data":[
      {
          "id":"Qwen2.5-1.5B-Instruct_W8A8_RK3576"
      }
  ]
}
```

说明 Server 正常。

***

# 九、配置 Open WebUI

进入：

```
Admin Panel
        │
Settings
        │
Connections
        │
OpenAI Connections
```

新增连接：

Base URL：

```
http://200.200.200.192:8080/v1
```

API Key：

```
sk-test
```

（RKLLM Server 如果不校验，可填写任意非空字符串。）

保存。

***

# 十、验证连接

模型列表应出现：

```
Qwen2.5-1.5B-Instruct_W8A8_RK3576
```

即可开始聊天。

***

# 十一、遇到的问题

## 1. 浏览器打不开 Open WebUI

原因：

Docker 没有映射端口。

错误：

```
PORTS

8080/tcp
```

正确：

```
0.0.0.0:3000->8080/tcp
```

***

## 2. curl localhost:3000 失败

说明：

Open WebUI 没有监听到 Windows。

检查：

```
docker ps
```

***

## 3. Open WebUI 无法获取模型

首先验证：

```bash
curl http://200.200.200.192:8080/v1/models
```

如果失败：

说明 RKLLM Server 问题。

如果成功：

说明 Open WebUI 配置错误。

***

## 4. 提示 Context 超长

开发板日志：

```
The length of prompt is greater than max context

prompt:5688

max context:4096
```

原因：

Open WebUI 发送的不仅是用户输入，还包括：

- System Prompt
- Chat History
- 模型模板
- 元数据

因此 Prompt 会远大于输入内容。

解决方法：

提高 RKLLM Server 的 Max Context。

例如：

```
4096
```

修改为：

```
8192
```

修改后即可正常对话。

***

## 5. Arena Model

Open WebUI 默认可能启用：

```
Arena Model
```

建议直接选择：

```
Qwen2.5-1.5B-Instruct_W8A8_RK3576
```

避免多模型同时请求。

***

# 十二、整体架构

```
                Browser
                    │
                    │
                    ▼
          Open WebUI (Docker)
          Windows 200.200.200.67
                    │
                    │ OpenAI API
                    │
                    ▼
        RKLLM Server (Flask/FastAPI)
        RK3576 200.200.200.192
                    │
                    ▼
             RKLLM Runtime
                    │
                    ▼
              RK3576 NPU
```

***

# 十三、验证流程

```
RKLLM Demo
      │
      ▼
RKLLM Server
      │
      ▼
curl /v1/models
      │
      ▼
Open WebUI
      │
      ▼
浏览器聊天
```

***

# 十四、常用命令

查看容器：

```powershell
docker ps
```

查看日志：

```powershell
docker logs open-webui
```

停止：

```powershell
docker stop open-webui
```

启动：

```powershell
docker start open-webui
```

删除：

```powershell
docker rm -f open-webui
```

重新创建：

```powershell
docker run -d ^
  --name open-webui ^
  -p 3000:8080 ^
  -v open-webui:/app/backend/data ^
  ghcr.io/open-webui/open-webui:latest
```

测试模型接口：

```bash
curl http://200.200.200.192:8080/v1/models
```

测试聊天接口：

```bash
curl http://200.200.200.192:8080/v1/chat/completions
```

