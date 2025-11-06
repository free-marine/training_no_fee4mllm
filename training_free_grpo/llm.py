import time
import openai
from utu.utils import EnvUtils

class LLM:
    def __init__(self):
        EnvUtils.assert_env(["UTU_LLM_TYPE", "UTU_LLM_MODEL", "UTU_LLM_BASE_URL", "UTU_LLM_API_KEY"])
        self.model_name = EnvUtils.get_env("UTU_LLM_MODEL")
        self.client = openai.OpenAI(
            api_key=EnvUtils.get_env("UTU_LLM_API_KEY"),
            base_url=EnvUtils.get_env("UTU_LLM_BASE_URL"),
        )

    def chat(self, messages_or_prompt, max_tokens=8192, temperature=0, max_retries=3, return_reasoning=False, image=None,demand_message = False):
        for _ in range(max_retries):
            try:
                if image == None:
                    if isinstance(messages_or_prompt, str):
                        messages = [{"role": "user", "content": messages_or_prompt}]
                    elif isinstance(messages_or_prompt, list):
                        messages = messages_or_prompt
                    else:
                        raise ValueError("messages_or_prompt must be a string or a list of messages.")
                else:
                    if isinstance(messages_or_prompt, str):
                        messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    # 需要注意，传入Base64，图像格式（即image/{format}）需要与支持的图片列表中的Content Type保持一致。"f"是字符串格式化的方法。
                                    # PNG图像：  f"data:image/png;base64,{base64_image}"
                                    # JPEG图像： f"data:image/jpeg;base64,{base64_image}"
                                    # WEBP图像： f"data:image/webp;base64,{base64_image}"
                                    "image_url": {"url": f"data:image/png;base64,{image}"}, 
                                },
                                {"type": "text", "text": messages_or_prompt + f"\n\nYour answer should be wrapped by \\boxed{{}}."},
                            ],
                        }]
                    elif isinstance(messages_or_prompt, list):
                        messages = messages_or_prompt
                    else:
                        raise ValueError("messages_or_prompt must be a string or a list of messages.")

                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                response_text = response.choices[0].message.content.strip()
                if return_reasoning:
                    reasoning = response.choices[0].message.reasoning_content
                    return response_text, reasoning
                if demand_message:
                    return response_text, messages
                else:
                    return response_text

                

            except Exception as e:
                error = f"An unexpected error occurred: {e}"
                print(error)
            time.sleep(10)