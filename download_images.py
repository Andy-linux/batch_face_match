import os
import requests
import time

def download_images(urls, target_dir):
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': 'https://www.example-gallery.test/'
    }

    for i, url in enumerate(urls):
        filename = os.path.basename(url)
        filepath = os.path.join(target_dir, filename)
        
        if os.path.exists(filepath):
            print(f"Skipping {filename}, already exists.")
            continue
            
        try:
            print(f"Downloading {url} ...")
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                print(f"Saved to {filepath}")
            else:
                print(f"Failed to download {url}, status: {response.status_code}")
        except Exception as e:
            print(f"Error downloading {url}: {e}")
        
        # Small delay to be polite
        time.sleep(0.5)

if __name__ == "__main__":
    gallery_1_urls = [
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_002_bdc1.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_007_c213.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_009_02c2.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_015_121a.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_016_625a.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_017_9691.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_022_dba5.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_027_3725.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_032_0d87.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_035_803b.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_038_4089.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_044_6af1.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_048_02e6.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_052_d86b.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_053_c2a2.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_056_2fbc.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_061_c27c.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_062_c27c.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_066_5acd.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_069_51f8.jpg",
        "https://cdn.example-gallery.test/1280/7/841/23839131/23839131_071_853c.jpg"
    ]
    
    gallery_2_urls = [
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_003_d888.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_011_1937.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_016_7c88.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_024_ed7e.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_027_2054.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_035_59b6.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_042_e853.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_043_e853.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_050_9677.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_059_c66c.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_063_7514.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_070_fe92.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_073_1557.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_082_9d0b.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_087_0f75.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_096_5d69.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_099_6823.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_103_40ee.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_114_bbcb.jpg",
        "https://cdn.example-gallery.test/1280/7/697/28361407/28361407_116_8d0e.jpg"
    ]
    
    download_images(gallery_1_urls, r"D:\workspace\insightface\input\post\23839131")
    download_images(gallery_2_urls, r"D:\workspace\insightface\input\post\28361407")
