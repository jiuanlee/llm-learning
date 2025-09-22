import json
import re

import scrapy.spiders
from scrapy import cmdline


class HlsokSpider(scrapy.Spider):
    name = 'hlsok'
    allowed_domains = ['hlsok.com']
    start_urls = ['https://www.hlsok.com/major/seek/101.html']
    t = 0

    def parse(self, response, **kwargs):
        id = re.findall('https://www\\.hlsok\\.com/major/seek/(\\d+)\\.html', response.url)[0]
        script_list = response.xpath('/html/script/text()')
        search = None
        for script in script_list:
            script_content = str(script.get().strip())
            print(script_content)
            if not script_content.startswith('var searchFields ='):
                continue
            search_raw = script_content.splitlines()[0].removeprefix('var searchFields =').removesuffix(';').strip()
            search = json.loads(search_raw)
        print(id)
        print(search)
        if len(search) > 1:
            param_1 = search[0]
            param_2 = search[1]
            for p1 in param_1['tips']:
                if not p1:
                    continue
                for p2 in param_2['tips']:
                    if not p2:
                        continue
                    cookie_dict = {param_1['id']: p1, param_2['id']: p2}
                    search_param = json.dumps(cookie_dict)
                    HlsokSpider.t += 1
                    yield scrapy.Request(url=f"https://www.hlsok.com/major/detail/{id}.html?_t={HlsokSpider.t}",
                                         callback=self.parse_table,
                                         cookies={f'major_{id}': search_param},
                                         cb_kwargs={'id': id, "cookie_dict": cookie_dict})
        else:
            param_1 = search[0]
            for p1 in param_1['tips']:
                if not p1:
                    continue
                cookie_dict = {param_1['id']: p1}
                search_param = json.dumps(cookie_dict)
                HlsokSpider.t += 1
                yield scrapy.Request(
                    url=f"https://www.hlsok.com/major/detail/{id}.html?_t={HlsokSpider.t}",
                    callback=self.parse_table,
                    cookies={f'major_{id}': search_param},
                    cb_kwargs={'id': id, "cookie_dict": cookie_dict})

    def parse_table(self, response, id, cookie_dict, **kwargs):
        heads = response.xpath('//*[@id="table1"]/thead/tr/th/div/text()')
        names = []
        for head in heads:
            name = head.get().strip()
            if not name:
                continue
            names.append(name)
        root = {"id": id, "items": []}
        root.update(cookie_dict)
        items: list = root["items"]
        trs = response.xpath('//*[@id="table1"]/tbody/tr')
        for tr in trs:
            item = {}
            items.append(item)
            tds = tr.xpath("td/div/text()")
            for i, td in enumerate(tds):
                item[names[i]] = td.get().strip()
        yield root


if __name__ == '__main__':
    cmdline.execute("scrapy crawl hlsok -o hlsokItems.json".split())
