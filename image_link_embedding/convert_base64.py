import os
import base64
import random
import pandas as pd

# ====== CONFIG ======
IMAGE_FOLDER = r"D:\learning_ai\image_link_embedding\data"
OUTPUT_FILE = r"D:\learning_ai\image_link_embedding\output.xlsx"

# ====== DANH SÁCH NỘI DUNG LUẬT MẪU ======
LAW_CONTENTS = [
    """Điều luật này quy định về quyền và nghĩa vụ của tổ chức, cá nhân trong quá trình sử dụng đất. Người sử dụng đất phải thực hiện đúng mục đích sử dụng đã được cơ quan có thẩm quyền phê duyệt. Mọi hành vi chuyển nhượng, cho thuê hoặc thế chấp quyền sử dụng đất phải tuân thủ quy định của pháp luật. Cơ quan quản lý nhà nước có trách nhiệm kiểm tra, giám sát việc thực hiện các quyền này. Trường hợp vi phạm, cá nhân hoặc tổ chức có thể bị xử phạt hành chính hoặc thu hồi quyền sử dụng đất.""",

    """Điều luật này đề cập đến nguyên tắc cấp giấy chứng nhận quyền sử dụng đất cho cá nhân và tổ chức. Việc cấp giấy chứng nhận phải dựa trên hồ sơ hợp lệ, nguồn gốc sử dụng đất rõ ràng và không có tranh chấp. Người đề nghị cấp giấy chứng nhận phải cung cấp đầy đủ giấy tờ chứng minh quyền sử dụng đất. Cơ quan có thẩm quyền phải giải quyết hồ sơ trong thời hạn luật định. Nếu hồ sơ không đủ điều kiện, cơ quan tiếp nhận phải thông báo lý do bằng văn bản.""",

    """Điều luật này quy định về trách nhiệm của doanh nghiệp trong hoạt động đầu tư tại Việt Nam. Doanh nghiệp phải thực hiện đúng nội dung dự án đầu tư đã đăng ký hoặc được chấp thuận. Trong quá trình hoạt động, doanh nghiệp có nghĩa vụ báo cáo tiến độ, tình hình sử dụng vốn và lao động theo yêu cầu của cơ quan quản lý. Mọi thay đổi về quy mô, địa điểm hoặc mục tiêu dự án phải được thực hiện theo thủ tục pháp luật. Việc không tuân thủ có thể dẫn đến đình chỉ hoặc chấm dứt hoạt động đầu tư.""",

    """Điều luật này quy định về bảo vệ quyền lợi hợp pháp của nhà đầu tư nước ngoài. Nhà đầu tư nước ngoài được đối xử bình đẳng trong phạm vi các cam kết và quy định của pháp luật Việt Nam. Tài sản hợp pháp của nhà đầu tư không bị quốc hữu hóa hoặc tịch thu trái pháp luật. Trong trường hợp cần thiết vì lý do quốc phòng, an ninh hoặc lợi ích công cộng, việc trưng mua, trưng dụng phải được bồi thường theo quy định. Nhà đầu tư có quyền khiếu nại hoặc khởi kiện khi quyền lợi bị xâm phạm.""",

    """Điều luật này quy định về trình tự thực hiện thủ tục đăng ký doanh nghiệp. Người thành lập doanh nghiệp phải chuẩn bị hồ sơ đầy đủ theo loại hình doanh nghiệp dự kiến thành lập. Hồ sơ đăng ký phải bao gồm thông tin về tên doanh nghiệp, địa chỉ trụ sở, ngành nghề kinh doanh và người đại diện theo pháp luật. Cơ quan đăng ký kinh doanh có trách nhiệm xem xét tính hợp lệ của hồ sơ. Nếu hồ sơ hợp lệ, doanh nghiệp sẽ được cấp giấy chứng nhận đăng ký doanh nghiệp theo thời hạn quy định.""",

    """Điều luật này quy định về nghĩa vụ nộp thuế của tổ chức, cá nhân có hoạt động kinh doanh. Người nộp thuế phải kê khai trung thực, đầy đủ và đúng thời hạn các khoản thuế phát sinh. Cơ quan thuế có quyền kiểm tra hồ sơ, chứng từ và yêu cầu giải trình khi cần thiết. Trường hợp kê khai sai hoặc chậm nộp thuế, người nộp thuế có thể bị xử phạt theo quy định. Việc thực hiện đầy đủ nghĩa vụ thuế là căn cứ quan trọng để đánh giá mức độ tuân thủ pháp luật.""",

    """Điều luật này quy định về hợp đồng lao động giữa người lao động và người sử dụng lao động. Hợp đồng lao động phải được giao kết trên nguyên tắc tự nguyện, bình đẳng và trung thực. Nội dung hợp đồng phải thể hiện rõ công việc, tiền lương, thời giờ làm việc, quyền và nghĩa vụ của các bên. Người sử dụng lao động không được ép buộc người lao động thực hiện công việc trái với thỏa thuận. Khi chấm dứt hợp đồng, các bên phải tuân thủ điều kiện và thời hạn báo trước theo pháp luật.""",

    """Điều luật này quy định về bảo hiểm xã hội bắt buộc đối với người lao động. Người sử dụng lao động có trách nhiệm đăng ký và đóng bảo hiểm xã hội cho người lao động thuộc đối tượng tham gia. Mức đóng và phương thức đóng được thực hiện theo quy định của pháp luật về bảo hiểm xã hội. Người lao động có quyền được hưởng các chế độ khi đáp ứng đủ điều kiện. Trường hợp doanh nghiệp trốn đóng hoặc chậm đóng bảo hiểm, cơ quan có thẩm quyền có thể xử lý theo quy định.""",

    """Điều luật này quy định về việc giải quyết tranh chấp đất đai. Tranh chấp đất đai trước hết được khuyến khích hòa giải tại cơ sở. Nếu hòa giải không thành, các bên có quyền gửi đơn đến cơ quan có thẩm quyền hoặc khởi kiện tại tòa án. Hồ sơ giải quyết tranh chấp phải bao gồm tài liệu chứng minh quá trình sử dụng đất và quyền lợi liên quan. Quyết định giải quyết tranh chấp phải bảo đảm khách quan, công bằng và đúng pháp luật.""",

    """Điều luật này quy định về điều kiện chuyển nhượng quyền sử dụng đất. Người sử dụng đất chỉ được chuyển nhượng khi có giấy chứng nhận hợp pháp và đất không có tranh chấp. Quyền sử dụng đất không được chuyển nhượng nếu đang bị kê biên để bảo đảm thi hành án. Hợp đồng chuyển nhượng phải được lập thành văn bản và công chứng hoặc chứng thực theo quy định. Việc đăng ký biến động đất đai là thủ tục bắt buộc sau khi chuyển nhượng.""",

    """Điều luật này quy định về bảo vệ môi trường trong hoạt động sản xuất kinh doanh. Tổ chức, cá nhân phải thực hiện các biện pháp phòng ngừa, giảm thiểu và xử lý chất thải phát sinh. Dự án có nguy cơ tác động xấu đến môi trường phải thực hiện đánh giá tác động môi trường theo quy định. Cơ sở sản xuất phải vận hành hệ thống xử lý chất thải đúng tiêu chuẩn kỹ thuật. Hành vi gây ô nhiễm môi trường có thể bị xử phạt hoặc buộc khắc phục hậu quả.""",

    """Điều luật này quy định về quyền tiếp cận thông tin của công dân. Công dân có quyền yêu cầu cơ quan nhà nước cung cấp thông tin trong phạm vi pháp luật cho phép. Cơ quan nhà nước có trách nhiệm tiếp nhận, xử lý và phản hồi yêu cầu cung cấp thông tin. Một số thông tin liên quan đến bí mật nhà nước, đời sống riêng tư hoặc bí mật kinh doanh có thể bị hạn chế tiếp cận. Việc từ chối cung cấp thông tin phải được giải thích rõ lý do.""",

    """Điều luật này quy định về trách nhiệm bồi thường thiệt hại ngoài hợp đồng. Người nào có hành vi xâm phạm tính mạng, sức khỏe, tài sản hoặc quyền lợi hợp pháp của người khác thì phải bồi thường. Mức bồi thường được xác định dựa trên thiệt hại thực tế và mức độ lỗi của các bên. Các bên có thể thỏa thuận về hình thức và phương thức bồi thường. Nếu không thỏa thuận được, tranh chấp có thể được giải quyết tại tòa án.""",

    """Điều luật này quy định về giao dịch dân sự và điều kiện có hiệu lực của giao dịch. Giao dịch dân sự có hiệu lực khi chủ thể có năng lực pháp luật và năng lực hành vi phù hợp. Nội dung và mục đích của giao dịch không được vi phạm điều cấm của luật hoặc trái đạo đức xã hội. Các bên tham gia giao dịch phải hoàn toàn tự nguyện. Trường hợp giao dịch bị vô hiệu, các bên phải hoàn trả cho nhau những gì đã nhận.""",

    """Điều luật này quy định về quyền sở hữu tài sản của cá nhân và tổ chức. Chủ sở hữu có quyền chiếm hữu, sử dụng và định đoạt tài sản theo quy định của pháp luật. Việc thực hiện quyền sở hữu không được gây thiệt hại đến lợi ích công cộng hoặc quyền lợi hợp pháp của người khác. Tài sản hợp pháp được pháp luật bảo vệ. Khi quyền sở hữu bị xâm phạm, chủ sở hữu có quyền yêu cầu chấm dứt hành vi vi phạm và bồi thường thiệt hại.""",

    """Điều luật này quy định về xử phạt vi phạm hành chính trong lĩnh vực xây dựng. Cá nhân, tổ chức thi công công trình không có giấy phép hoặc sai nội dung giấy phép có thể bị xử phạt. Cơ quan có thẩm quyền có quyền yêu cầu dừng thi công để kiểm tra và xử lý vi phạm. Trường hợp công trình xây dựng trái phép, chủ đầu tư có thể bị buộc tháo dỡ phần vi phạm. Việc xử phạt phải căn cứ vào tính chất, mức độ và hậu quả của hành vi vi phạm.""",

    """Điều luật này quy định về nguyên tắc quản lý và sử dụng dữ liệu cá nhân. Việc thu thập, lưu trữ và xử lý dữ liệu cá nhân phải có mục đích rõ ràng và phù hợp với quy định pháp luật. Chủ thể dữ liệu có quyền được biết, đồng ý và yêu cầu chỉnh sửa thông tin cá nhân của mình. Tổ chức xử lý dữ liệu phải áp dụng biện pháp bảo mật phù hợp để tránh rò rỉ hoặc sử dụng sai mục đích. Hành vi mua bán, tiết lộ hoặc lạm dụng dữ liệu cá nhân có thể bị xử lý theo quy định."""
]


# ====== HÀM ENCODE BASE64 ======
def encode_image_to_base64(image_path):
    try:
        with open(image_path, "rb") as img_file:
            encoded_string = base64.b64encode(img_file.read()).decode("utf-8")
        return encoded_string
    except Exception as e:
        print(f"Lỗi đọc file {image_path}: {e}")
        return None


# ====== LẤY DANH SÁCH ẢNH ======
image_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(image_extensions)
]

# Sắp xếp để STT ổn định, tránh mỗi lần chạy ra thứ tự khác nhau
image_files = sorted(image_files)

# ====== XỬ LÝ ======
data = []

for idx, image_name in enumerate(image_files, start=1):
    image_path = os.path.join(IMAGE_FOLDER, image_name)

    base64_str = encode_image_to_base64(image_path)

    if base64_str:
        # Nếu có đúng 17 ảnh thì mỗi ảnh lấy 1 nội dung khác nhau
        # Nếu số ảnh nhiều hơn 17 thì random tiếp
        if idx <= len(LAW_CONTENTS):
            noi_dung = LAW_CONTENTS[idx - 1]
        else:
            noi_dung = random.choice(LAW_CONTENTS)

        data.append({
            "STT": idx,
            "Tên ảnh": image_name,
            "Nội dung": noi_dung,
            "Base64": base64_str
        })

    print(f"\rĐã xử lý: {idx}/{len(image_files)} ảnh", end="")

print("\nHoàn thành!")

# ====== LƯU EXCEL ======
df = pd.DataFrame(data)
df.to_excel(OUTPUT_FILE, index=False)

print(f"Đã lưu file tại: {OUTPUT_FILE}")