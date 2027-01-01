// Single-slot experiment. All proposals still go through target verification.
#include "ngram-map.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unistd.h>
using V=llama_tokens;
V common_ngram_simple_draft(const common_ngram_simple_config &cfg,const V &history,llama_token last) {
    static thread_local V prompt;
    static thread_local size_t prev=0;
    if (history.size()<=prev || history.size()<prompt.size() ||
        !std::equal(prompt.begin(),prompt.end(),history.begin())) prompt=history;
    prev=history.size();
    const char *flag=std::getenv("MOSAIC_EDIT_FLAG");
    if (!flag || access(flag,F_OK) || prompt.size()>8192) return {};
    V out(history.begin()+prompt.size(),history.end());
    out.push_back(last);
    if(out.size()<6 || out.size()>1024) return {};
    // A leading space or merged newline can change the first source token.
    size_t j=0;
    auto it=prompt.end();
    for(;j+3<=out.size() && j<=4;++j){
        it=std::search(prompt.begin(),prompt.end(),out.begin()+j,out.begin()+j+3);
        if(it!=prompt.end()) break;
    }
    if(it==prompt.end()) return {};
    size_t i=it-prompt.begin();
    std::map<V,std::pair<V,int>> edits;
    while(j<out.size() && i<prompt.size()){
        if(prompt[i]==out[j]){++i;++j;continue;}
        // Resynchronize variable-length edits against three confirmed tokens.
        bool found=false;
        for(size_t cost=1;cost<=8 && !found;++cost) for(size_t a=1;a<=cost;++a){
            size_t b=cost-a;
            if(i+a+3>prompt.size() || j+b+3>out.size()) continue;
            if(!std::equal(out.begin()+j+b,out.begin()+j+b+3,prompt.begin()+i+a)) continue;
            V key(prompt.begin()+i,prompt.begin()+i+a), value(out.begin()+j,out.begin()+j+b);
            auto &vote=edits[key];
            if(!vote.second) vote.first=value;
            vote.second=vote.second<0 || vote.first!=value ? -1 : vote.second+1;
            i+=a;j+=b;found=true;break;
        }
        if(!found) return {};
    }
    V result;
    while(i<prompt.size() && result.size()<cfg.size_mgram){
        bool changed=false;
        for(auto &[key,v]:edits){
            if(v.second<2 || i+key.size()>prompt.size() ||
               !std::equal(key.begin(),key.end(),prompt.begin()+i)) continue;
            result.insert(result.end(),v.first.begin(),v.first.end());
            i+=key.size();changed=true;break;
        }
        if(!changed) result.push_back(prompt[i++]);
    }
    if(result.size()>cfg.size_mgram) result.resize(cfg.size_mgram);
    if(!result.empty()) std::fprintf(stderr,"edit draft %zu %zu\n",out.size(),result.size());
    return result;
}
