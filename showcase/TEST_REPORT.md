# 验证记录

运行 `C:\Users\34748\anaconda3\python.exe showcase/test_operational.py`：真实 wear 示例产生 200 个逐窗结果、归一化五类概率、记录预测 wear、告警、人工标注与确认；同一活动输入去重成功。双通道 MAT 加载、取消、缺失权重提示、质量告警通过。与原 M5 整段推理概率在 0.02 容差内；该模型不确定性前向带随机采样，独立调用不要求逐位一致。测试结果写入临时目录并自动清理。

运行 `C:\Users\34748\anaconda3\python.exe showcase/test_browser_operational.py`：本机浏览器完成 M5 推理、MAT 上传、历史回放播放/暂停，七页无 Streamlit 异常；测试生成的诊断记录随后清理。页面截图见 `screenshots/10_运营诊断工作台.png` 和 `11_运营模型管理.png`。重启后 8504 端口健康检查返回 HTTP 200。模块编译与 `git diff --check` 通过。

尚未验证硬件传感器、Phase 2.5 在线推理及正式多用户部署；对应功能明确标记未就绪。
