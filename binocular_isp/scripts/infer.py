from ultralytics import YOLO

# 加载你训练好的模型（使用正斜杠 / 避免转义问题）
model = YOLO("D:/firstwork/RAW_Image/binocular_isp/data/best.pt")

# 加载你的测试图片
image_path = "D:/firstwork/RAW_Image/00000111.JPG"
results = model(image_path)

# 遍历检测结果并打印
print(f"--- {image_path} 的检测结果 ---")
for box in results[0].boxes:
    coords = box.xyxy.tolist()[0]
    conf = box.conf.item()
    cls_id = box.cls.item()
    cls_name = model.names[int(cls_id)]
    print(f"检测到 {cls_name}，置信度：{conf:.2f}，坐标：[{coords[0]:.0f}, {coords[1]:.0f}, {coords[2]:.0f}, {coords[3]:.0f}]")

print("--- 检测结束 ---")

# 弹出窗口显示画了框的图片
results[0].show()

# 同时保存一份带框的结果图，方便之后查看
results[0].save("D:/firstwork/RAW_Image/00000111_result.jpg")
print("结果图已保存至 D:/firstwork/RAW_Image/00000111_result.jpg")