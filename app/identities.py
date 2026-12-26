"""Exact aliases from the reviewed ICC crosswalk, keyed by registry ID."""
import csv
import re
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize


def key(name):
    value = normalize("NFKD", name.casefold().replace("’", "'"))
    value = re.sub(r"[\u0300-\u036f.']", "", value)
    return " ".join(re.findall(r"\w+", value))


class Players:
    def __init__(self, players):
        self.labels = dict(zip(players.batter_id,players.batter))
        self.names = defaultdict(set)
        for pid,label in self.labels.items():
            self.names[key(label)].add(pid)
            self.names[pid].add(pid)
            self.names[key(label).split()[-1]].add(pid)
            parts = label.split()
            if len(parts)>1 and parts[0].isupper():
                self.names[key(" ".join(parts[0])+" "+" ".join(parts[1:]))].add(pid)
        with (Path(__file__).resolve().parents[1]/"scripts/icc_identities.csv").open(
                encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                pid = row["batter_id"]
                if pid in self.labels and self.labels[pid]==row["batter"]:
                    self.names[key(row["Player"])].add(pid)
        extra = {
            "MS Dhoni": ["Mahendra Singh Dhoni","Mahendra Dhoni","M S Dhoni"],
            "AB de Villiers": ["ABD","AB Devilliers","Abraham Benjamin de Villiers","de Villiers"],
            "SR Tendulkar": ["Sachin Ramesh Tendulkar","Sachin"],
            "V Kohli": ["Virat"], "RG Sharma": ["Rohit"], "KC Sangakkara": ["Sanga"],
            "MM Ali": ["Moeen Ali"], "Mohammad Yousuf": ["Yousuf Youhana","Mohammed Yousuf"],
            "DJ Mitchell": ["Daryl Mitchell"], "Babar Azam": ["Babar"],
            "JE Root": ["Joe Root"], "KL Rahul": ["K L Rahul"],
            "RA Jadeja": ["Ravindra Jadeja"], "HH Pandya": ["Hardik Pandya"],
            "R Ashwin": ["Ravichandran Ashwin"], "TM Head": ["Travis Head"],
            "RR Pant": ["Rishabh Pant"], "BB McCullum": ["Brendon McCullum"],
            "GJ Maxwell": ["Glenn Maxwell"], "SC Ganguly": ["Sourav Ganguly"],
            "CH Gayle": ["Chris Gayle"], "DPMD Jayawardene": ["Mahela Jayawardene"],
        }
        by_name = {name:pid for pid,name in self.labels.items()}
        for label,aliases in extra.items():
            if label in by_name:
                for alias in aliases:
                    self.names[key(alias)].add(by_name[label])
        self.width = max(len(name.split()) for name in self.names)

    def lookup(self,name):
        ids = self.names.get(key(name),set())
        if not ids:
            return None, "Player not found among qualified batters. Use the name shown in Rankings."
        if len(ids)>1:
            return None, "Please specify one of: " + ", ".join(sorted(self.labels[i] for i in ids))
        return next(iter(ids)), None
