import { md, typeset } from '../md.js';
// Equations name their scope. Variant-specific implementations remain documented by the registry's P6 note.
export function objective(host, s, m, lit = '') {
    const n = (v, k) => lit === k ? `\\color{#3ecfe0}{${Number(v)}}` : String(Number(v));
    const beta = n(s.beta, 'beta'), kl = n(s.kl_beta, 'kl_beta'), eps = n(s.clip_eps || s.ppo_eps, 'clip_eps'), gamma = n(s.simpo_gamma, 'simpo_gamma');
    const equations = {
        sft: '\\mathcal L=-\\mathbb E_t\\log p_\\theta(y_t\\mid x,y_{<t})',
        dft: '\\mathcal L=-\\mathbb E_t[\\operatorname{sg}(p_\\theta(y_t))\\log p_\\theta(y_t)]',
        cpt: '\\mathcal L=-\\sum_{t=1}^{T}\\log p_\\theta(x_t\\mid x_{<t})',
        dpo: `\\mathcal L=-\\log\\sigma(${beta}\\,\\Delta\\log(${s.ref_free ? '\\pi_\\theta' : '\\pi_\\theta/\\pi_{\\rm ref}'}))`,
        orpo: `\\mathcal L=\\mathcal L_{\\rm SFT}-${beta}\\log\\sigma\\!\\left(\\log\\frac{\\operatorname{odds}_\\theta(y^+)}{\\operatorname{odds}_\\theta(y^-)}\\right)`,
        cpo: s.cpo_loss === 'simpo' ? `\\mathcal L=-\\log\\sigma(${beta}\\,\\Delta\\overline{\\log\\pi_\\theta}-${gamma})` : `\\mathcal L=\\mathcal L_{\\rm preference}+${n(s.cpo_alpha, 'cpo_alpha')}\\,\\mathcal L_{\\rm BC}`,
        kto: `\\mathcal L=\\mathbb E[\\lambda_y(1-v_y(\\beta\\log(\\pi_\\theta/\\pi_{\\rm ref})-z_{\\rm ref}))],\\quad\\beta=${beta}`,
        grpo: `\\mathcal J=\\mathbb E[\\min(r_t\\widehat A_t,\\operatorname{clip}(r_t,1-${eps},1+${n(s.clip_eps_high || s.clip_eps, 'clip_eps_high')})\\widehat A_t)]-${kl}D_{\\rm KL}`,
        rloo: `\\widehat A_i=R_i-\\frac{1}{G-1}\\sum_{j\\ne i}R_j,\\quad G=${n(s.group_size, 'group_size')}`,
        klpo: `\\mathcal J=\\mathbb E[\\widehat A\\log\\pi_\\theta]-${kl}\\widehat D_{\\rm KL}`,
        ppo: `\\mathcal J=\\mathbb E[\\min(r\\widehat A,\\operatorname{clip}(r,1-${n(s.ppo_eps, 'ppo_eps')},1+${n(s.ppo_eps, 'ppo_eps')})\\widehat A)]-${kl}D_{\\rm KL}`,
        online_dpo: `\\mathcal L=-\\log\\sigma(\\beta\\,\\Delta\\log(\\pi_\\theta/\\pi_{\\rm ref})),\\quad(y^+,y^-)\\sim\\pi_\\theta`,
        xpo: '\\mathcal J=\\mathcal J_{\\rm OnlineDPO}+\\alpha\\,\\mathcal J_{\\rm exploration}',
        rlhf_reinforce: `\\nabla\\mathcal J=\\mathbb E[(R-b)\\nabla\\log\\pi_\\theta]-${kl}\\nabla D_{\\rm KL}`,
        reward: `\\mathcal L=-\\log\\sigma(r_\\theta(y^+)-r_\\theta(y^-))+${n(s.center_rewards, 'center_rewards')}\\,\\mathcal L_{\\rm centre}`,
        prm: '\\mathcal L=-\\sum_{t\\in\\text{step ends}}\\log p_\\theta(c_t\\mid x_{\\le t})',
        decision: '\\mathcal L=-\\sum_k y_k\\log p_\\theta(k\\mid x),\\quad p_T=\\operatorname{softmax}(z/T)',
        vision_sft: '\\mathcal L=-\\mathbb E_t\\log p_\\theta(y_t\\mid I,x,y_{<t})',
    };
    const variant = s.method === 'dpo' && s.dpo_loss !== 'sigmoid' ? `${m.label} · ${s.dpo_loss} (sigmoid reference equation)` : s.method === 'grpo' ? `${m.label} · ${s.grpo_loss} (clipped policy form)` : m.label;
    host.innerHTML = '<div class="a-label"></div>' + md(`$$${equations[s.method] || '\\mathcal L(\\theta)'}$$`);
    host.firstChild.textContent = variant + ' objective';
    host.dataset.note = 'atelier.method-' + s.method;
    host.setAttribute('aria-label', variant + ' objective');
    host.dataset.tip = variant;
    typeset(host);
}
