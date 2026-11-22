// Native controls consume the canonical interface export. No HTTP server or web engine.
import AppKit
import CoreText
import QuartzCore

let fm = FileManager.default
let resources = Bundle.main.resourceURL!
let home = fm.homeDirectoryForCurrentUser
var settingsURL = ProcessInfo.processInfo.environment["BISTRO_SETTINGS_DIR"].map { URL(fileURLWithPath:$0) } ?? home.appendingPathComponent(".bistro_local")
let ink = NSColor(srgbRed:0.91,green:0.90,blue:0.87,alpha:1)
let panelColor = NSColor(srgbRed:0.09,green:0.09,blue:0.105,alpha:1)
let line = NSColor(srgbRed:0.22,green:0.22,blue:0.24,alpha:1)
let teal = NSColor(srgbRed:0.24,green:0.81,blue:0.88,alpha:1)
let red = NSColor(srgbRed:0.76,green:0.15,blue:0.18,alpha:1)
let gilt = NSColor(srgbRed:0.79,green:0.64,blue:0.15,alpha:1)
let parchment = NSColor(srgbRed:0.94,green:0.88,blue:0.78,alpha:1)
let voidColor = NSColor(srgbRed:0.071,green:0.075,blue:0.082,alpha:1)
let barColor = NSColor(srgbRed:0.075,green:0.063,blue:0.075,alpha:1)
let null = NSNull()
var interfaceFontScale:CGFloat = 1
var compactInterface = false
func string(_ v:Any?) -> String { guard let v=v, !(v is NSNull) else{return ""};return v as? String ?? String(describing:v) }
func font(_ name:String="BistroNeueral-Regular",_ size:CGFloat=13)->NSFont { let n=size <= 20 ? size*interfaceFontScale : size;return NSFont(name:name,size:n) ?? NSFont.systemFont(ofSize:n) }
func mono(_ size:CGFloat=12)->NSFont { let n=size*interfaceFontScale;return NSFont(name:"IBMPlexMono",size:n) ?? NSFont.monospacedSystemFont(ofSize:n,weight:.regular) }
func label(_ text:String,_ size:CGFloat=13)->NSTextField { let l=NSTextField(wrappingLabelWithString:text);l.font=font("BistroNeueral-Regular",size);l.textColor=ink;l.isSelectable=true;l.setContentCompressionResistancePriority(.defaultLow,for:.horizontal);return l }
func stack(_ axis:NSUserInterfaceLayoutOrientation = .vertical,_ spacing:CGFloat=8)->NSStackView { let s=NSStackView();s.orientation=axis;s.alignment=axis == .vertical ? .leading : .top;s.spacing=compactInterface ? spacing*0.75 : spacing;s.distribution = .fill;s.translatesAutoresizingMaskIntoConstraints=false;return s }
func scroll(_ view:NSView)->NSScrollView { let s=NSScrollView();s.hasVerticalScroller=true;s.drawsBackground=false;s.documentView=view;view.translatesAutoresizingMaskIntoConstraints=false;NSLayoutConstraint.activate([view.leadingAnchor.constraint(equalTo:s.contentView.leadingAnchor),view.trailingAnchor.constraint(equalTo:s.contentView.trailingAnchor),view.topAnchor.constraint(equalTo:s.contentView.topAnchor)]);return s }
func plainText(_ text:String)->String {
    var s=text.replacingOccurrences(of:"(?is)<(script|style|svg)\\b.*?</\\1>",with:"",options:.regularExpression)
    s=s.replacingOccurrences(of:"(?i)<(?:br\\s*/?|/p|/div|/h[1-6]|/tr|/li)>",with:"\n",options:.regularExpression)
    s=s.replacingOccurrences(of:"<[^>]+>",with:"",options:.regularExpression)
    for (a,b) in [("&amp;","&"),("&lt;","<"),("&gt;",">"),("&quot;","\""),("&#39;","'"),("&nbsp;"," ")]{s=s.replacingOccurrences(of:a,with:b)}
    return s.trimmingCharacters(in:.whitespacesAndNewlines)
}
// Gradio emits both [label, value] pairs and bare values in choice updates.
func choices(_ value:Any?) -> [(String,Any)] {
    guard let values=value as? [Any] else{return []}
    return values.map { item in
        if let pair=item as? [Any],pair.count>=2{return (string(pair[0]),pair[1])}
        return (string(item),item)
    }
}

// Python's json.dumps escapes non-ASCII and includes spaces, whereas Foundation's
// encoder does neither consistently. Compare the parsed values instead of bytes.
func tableLookup(_ table:[String:Any], _ key:Any)->Any? {
    for (encoded,value) in table {
        guard let data=encoded.data(using:.utf8),
              let decoded=try? JSONSerialization.jsonObject(with:data,options:.fragmentsAllowed) else{continue}
        if NSObjectEqual(decoded,key){return value}
    }
    return nil
}
struct Node {
    let id:Int
    var children:[Node]?

    init?(_ value:Any) {
        guard let object=value as? [String:Any], let id=object["id"] as? Int else{return nil}
        self.id=id
        children=(object["children"] as? [Any])?.compactMap(Node.init)
    }
}
final class Component {
    let id:Int;let type:String;var props:[String:Any]
    private let essential:Set<String>;private var changed:Set<String>=[];private(set) var hydrated=false
    init(_ d:[String:Any]){id=d["id"] as! Int;type=d["type"] as! String;props=d["props"] as? [String:Any] ?? [:];essential=Set(props.keys)}
    var value:Any {get{props["value"] ?? null}set{props["value"]=newValue}}
    func update(_ key:String,_ value:Any){props[key]=value;changed.insert(key)}
    func hydrate(_ more:[String:Any]){props.merge(more){current,_ in current};hydrated=true}
    func evictDetails(){props=props.filter{essential.contains($0.key) || changed.contains($0.key) || $0.key=="value"};hydrated=false}
    var elem:String {string(props["elem_id"])}
    var classes:[String]{props["elem_classes"] as? [String] ?? []}
    var visible:Bool {props["visible"] as? Bool != false && !classes.contains("nx-hidden") && !classes.contains("nx-no-layout")}
}
final class BistroButton:NSButton {
    enum Appearance{case normal,primary,stop,tab,accordion}
    var appearanceStyle:Appearance = .normal
    override var intrinsicContentSize:NSSize{NSSize(width:max(50,(title as NSString).size(withAttributes:[.font:font ?? NSFont.systemFont(ofSize:13)]).width+22),height:31)}
    override func draw(_ dirtyRect:NSRect){
        let r=bounds.insetBy(dx:0.5,dy:0.5)
        switch appearanceStyle {
        case .primary:(isEnabled ? red : red.withAlphaComponent(0.35)).setFill();r.fill();red.setStroke();NSBezierPath(rect:r).stroke()
        case .tab:
            if state == .on{red.withAlphaComponent(0.09).setFill();r.fill();red.setFill();NSRect(x:r.minX,y:r.maxY-3,width:r.width,height:3).fill()}
        case .accordion:barColor.setFill();r.fill();line.setStroke();NSBezierPath(rect:r).stroke()
        case .normal,.stop:barColor.setFill();r.fill();(appearanceStyle == .stop ? red.withAlphaComponent(0.7) : gilt.withAlphaComponent(0.55)).setStroke();NSBezierPath(rect:r).stroke()
        }
        let f=font ?? NSFont.systemFont(ofSize:13),size=(title as NSString).size(withAttributes:[.font:f]);let color=isEnabled ? (appearanceStyle == .stop ? red : parchment) : NSColor.disabledControlTextColor
        let x:CGFloat=appearanceStyle == .accordion ? 11 : max(6,(bounds.width-size.width)/2)
        (title as NSString).draw(at:NSPoint(x:x,y:(bounds.height-size.height)/2),withAttributes:[.font:f,.foregroundColor:color])
        if appearanceStyle == .accordion{let arrow=state == .on ? "▾" : "◂";(arrow as NSString).draw(at:NSPoint(x:bounds.width-22,y:(bounds.height-size.height)/2),withAttributes:[.font:f,.foregroundColor:parchment])}
        if isHighlighted{teal.withAlphaComponent(0.12).setFill();r.fill()}
    }
}
final class Click:NSObject {
    let fn:()->Void
    init(_ fn:@escaping ()->Void){self.fn=fn}
    @objc func fire(_ sender:Any?){fn()}
}
final class FieldDelegate:NSObject,NSTextFieldDelegate,NSTextViewDelegate {
    let change:(Any,Bool)->Void
    init(_ change:@escaping (Any,Bool)->Void){self.change=change}
    func controlTextDidChange(_ n:Notification){if let f=n.object as? NSTextField{change(f.stringValue,false)}}
    func controlTextDidEndEditing(_ n:Notification){if let f=n.object as? NSTextField{change(f.stringValue,true)}}
    func control(_ control:NSControl,textView:NSTextView,doCommandBy s:Selector)->Bool {if s == #selector(NSResponder.insertNewline(_:)){change((control as? NSTextField)?.stringValue ?? "",true);return true};return false}
    func textDidChange(_ n:Notification){if let v=n.object as? NSTextView{change(v.string,false)}}
}
final class Surface:NSView {
    override var isFlipped:Bool{true}
    init(){super.init(frame:.zero)}
    required init?(coder:NSCoder){fatalError()}
    override func draw(_ rect:NSRect){voidColor.setFill();rect.fill()
        let center=NSPoint(x:bounds.midX,y:-bounds.height*0.40)
        for i in 0..<24{let angle=CGFloat(i) * CGFloat.pi / 12,path=NSBezierPath();path.move(to:center);path.line(to:NSPoint(x:center.x+cos(angle)*bounds.width*2,y:center.y+sin(angle)*bounds.height*2));path.lineWidth=3;gilt.withAlphaComponent(0.018).setStroke();path.stroke()}
        if let glow=NSGradient(starting:red.withAlphaComponent(0.12),ending:red.withAlphaComponent(0)){glow.draw(fromCenter:NSPoint(x:bounds.maxX*0.85,y:0),radius:0,toCenter:NSPoint(x:bounds.maxX*0.85,y:0),radius:bounds.width*0.55,options:.drawsBeforeStartingLocation)}
    }
}
final class BrandView:NSView {
    let image=NSImage(contentsOf:resources.appendingPathComponent("graphics/brand.svg"))
    override var isFlipped:Bool{true}
    override func draw(_ rect:NSRect){
        let scale=min(bounds.width/690,bounds.height/96);let box=NSRect(x:0,y:0,width:690*scale,height:96*scale)
        image?.draw(in:box,from:.zero,operation:.sourceOver,fraction:1,respectFlipped:true,hints:nil)
        for (text,name,size,x,y,shadow) in [("SLM","BistroVremena-Regular",56.0,14.0,62.0,red),("BISTRO","BistroMurena-Italic",60.0,232.0,61.0,NSColor(srgbRed:0.43,green:0.12,blue:0.10,alpha:1))]{
            let f=font(name,size*scale);let point=NSPoint(x:x*scale,y:y*scale-f.ascender)
            (text as NSString).draw(at:NSPoint(x:point.x+3*scale,y:point.y+3*scale),withAttributes:[.font:f,.kern:5*scale,.foregroundColor:shadow])
            (text as NSString).draw(at:point,withAttributes:[.font:f,.kern:5*scale,.foregroundColor:ink])
        }
    }
}
final class Banner:NSView {
    var images:[NSImageView]=[];let brand=BrandView();let core=NSImageView()
    init(source:String){super.init(frame:.zero);wantsLayer=true;layer?.masksToBounds=true
        let ring=NSImage(contentsOf:resources.appendingPathComponent("graphics/ring.svg"))
        for i in 0..<4{let view=NSImageView();view.image=ring;view.wantsLayer=true;addSubview(view);images.append(view)
            let scale=CABasicAnimation(keyPath:"transform.scale");scale.fromValue=0.14;scale.toValue=1.42;scale.duration=8
            let rotation=CABasicAnimation(keyPath:"transform.rotation.z");rotation.fromValue=i%2==0 ? 0 : Double.pi/12;rotation.toValue=i%2==0 ? 2*Double.pi/3 : -7*Double.pi/12;rotation.duration=8
            let opacity=CAKeyframeAnimation(keyPath:"opacity");opacity.values=[0,0.95,0.82,0];opacity.keyTimes=[0,0.18,0.78,1];opacity.duration=8
            let group=CAAnimationGroup();group.animations=[scale,rotation,opacity];group.duration=8;group.repeatCount = .infinity;group.timeOffset=Double(i)*2;view.layer?.add(group,forKey:"projection")
        }
        core.image=NSImage(contentsOf:resources.appendingPathComponent("graphics/core.svg"));core.wantsLayer=true;addSubview(core)
        let spin=CABasicAnimation(keyPath:"transform.rotation.z");spin.fromValue=0;spin.toValue = -2*Double.pi;spin.duration=18;spin.repeatCount = .infinity;core.layer?.add(spin,forKey:"core")
        addSubview(brand)
    }
    required init?(coder:NSCoder){fatalError()}
    override var isFlipped:Bool{true}
    override func layout(){super.layout();for v in images{v.frame=NSRect(x:-7,y:-7,width:100,height:100)};core.frame=NSRect(x:4,y:4,width:78,height:78);brand.frame=NSRect(x:96,y:4,width:min(690,bounds.width-96),height:83)}
    override func draw(_ r:NSRect){barColor.setFill();bounds.fill();red.setFill();NSRect(x:0,y:bounds.height-2,width:bounds.width,height:2).fill()}
}

final class DataGrid:NSObject,NSTableViewDataSource,NSTableViewDelegate {
    let table=NSTableView();let view=NSScrollView();var rows:[[Any]]=[];var headers:[String]=[];var variableHeights=false;var onEdit:(([[Any]])->Void)?;var onSelect:((Int,Int)->Void)?
    init(value:Any,headers:[String]=[],editable:Bool=false,height:CGFloat=210){super.init();self.headers=headers;table.delegate=self;table.dataSource=self;table.usesAlternatingRowBackgroundColors=false;table.backgroundColor=panelColor;table.rowHeight=27;table.gridStyleMask = .solidHorizontalGridLineMask;table.gridColor=line;table.target=self;table.action=#selector(selected);view.documentView=table;view.hasVerticalScroller=true;view.hasHorizontalScroller=true;view.heightAnchor.constraint(equalToConstant:height).isActive=true;update(value,headers:headers)
        table.allowsMultipleSelection=false
        if editable {onEdit={_ in}}
    }
    func update(_ value:Any,headers:[String]?=nil){
        if let d=value as? [String:Any]{rows=d["data"] as? [[Any]] ?? [];if let h=d["headers"] as? [String]{self.headers=h}}
        else{rows=value as? [[Any]] ?? []}
        if let h=headers,!h.isEmpty{self.headers=h}
        let n=max(self.headers.count,rows.map{$0.count}.max() ?? 1)
        if table.tableColumns.count != n{for c in table.tableColumns{table.removeTableColumn(c)};for i in 0..<n{let c=NSTableColumn(identifier:NSUserInterfaceItemIdentifier(String(i)));c.title=i<self.headers.count ? self.headers[i] : String(i+1);c.width=max(110,CGFloat(700/max(1,n)));table.addTableColumn(c)}}
        for (i,column) in table.tableColumns.enumerated(){column.title=i<self.headers.count ? self.headers[i] : String(i+1)}
        table.reloadData()
    }
    func numberOfRows(in tableView:NSTableView)->Int{rows.count}
    func tableView(_ t:NSTableView,viewFor c:NSTableColumn?,row:Int)->NSView? {let i=Int(c?.identifier.rawValue ?? "0") ?? 0;let text=string(i<rows[row].count ? rows[row][i] : "");let f=variableHeights ? NSTextField(wrappingLabelWithString:text) : NSTextField(string:text);f.isBordered=false;f.drawsBackground=false;f.textColor=ink;f.font=mono(11);f.isEditable=onEdit != nil;f.target=self;f.action=#selector(edited);f.tag=row*10000+i;return f}
    func tableView(_ tableView:NSTableView,heightOfRow row:Int)->CGFloat{
        guard variableHeights,row<rows.count,let last=rows[row].last else{return 27}
        let width=max(100,(tableView.tableColumns.last?.width ?? 500)-18)
        let rect=(string(last) as NSString).boundingRect(with:NSSize(width:width,height:.greatestFiniteMagnitude),options:[.usesLineFragmentOrigin,.usesFontLeading],attributes:[.font:mono(12)])
        return max(32,ceil(rect.height)+18)
    }
    @objc func edited(_ f:NSTextField){let r=f.tag/10000,c=f.tag%10000;guard r<rows.count,c<rows[r].count else{return};rows[r][c]=f.stringValue;onEdit?(rows)}
    @objc func selected(){if table.clickedRow>=0{onSelect?(table.clickedRow,max(0,table.clickedColumn))}}
}

struct PendingRequest {
    let action:Int
    let completion:(Bool)->Void
}
struct LightRequest {
    let action:Int
    let coalesce:Bool
    let completion:()->Void
}

final class NativeApp:NSObject,NSApplicationDelegate,NSWindowDelegate {
    var window:NSWindow!;var root=stack();var content=stack();var telemetry=NSTextField(labelWithString:"");var tabs=stack(.horizontal,4);var banner:Banner?;var tabButtons:[Int:NSButton]=[:]
    var components:[Int:Component]=[:];var nodes:[Int:Node]=[:];var functions:[Int:[String:Any]]=[:];var deps:[[String:Any]]=[];var tables:[String:Any]=[:]
    var layout:Node!;var activeTab=9;var mounted:[Int:NSView]=[:];var wrappers:[Int:NSView]=[:];var getters:[Int:()->Any]=[:];var retained:[Int:[AnyObject]]=[:];var currentOwner = -1;var grids:[Int:DataGrid]=[:];var combos:[Int:NativeComboDelegate]=[:];var dialogs:[String:NSWindow]=[:]
    var worker:Process?;var input:FileHandle?;var buffer=Data();var pending:[String:PendingRequest]=[:];var savedState:[String:Any]=[:];var idleTimer:Timer?;var monitorTimer:Timer?;var metrics:Process?;var metricsInput:FileHandle?;var metricBytes=Data();var monitorView:NativeMonitorView?;var rebuildScheduled=false
    var advisorProcess:Process?;var advisorInput:FileHandle?;var advisorBuffer=Data();var advisorIdle:Timer?
    var advisorPending:[String:LightRequest]=[:];var advisorLatest:[Int:String]=[:]
    var courseState:[String:Any] = ["working":[:],"revisions":[:],"groups":[]]
    var config:[String:Any]=[:];var source="";var python="";let sid=UUID().uuidString
    var detailCache:[Int:[Int:[String:Any]]]=[:];var detailClearScheduled=false
    var uiTables:[String:Any]=[:];var qpTable:[String:Any]=[:];var qpGroups:[String]=[]
    var rebuilding=false;var deferred:[Int:[Any]]=[:];var deferredOrder:[Int]=[]
    var afterAdvisors:[(Bool)->Void]=[];var advisorBatchFailed=false;var status=NSTextField(labelWithString:"")
    var activityTimer:Timer?;var activityView:NativeOperationView?;var lastActivity="",closedActivity="",automaticActivity="",scheduledActivityClose="",observedDelete=""
    var backupTimer:Timer?;var backupProcess:Process?;var backupAttempts:[String:Double]=[:]
    var workspaceTimer:Timer?;var workspaceSignature="";var workspaceSelection=""
    func applicationDidFinishLaunching(_ n:Notification){
        NSApp.appearance=NSAppearance(named:.darkAqua)
        do{
            try autoreleasepool{try load()}
            malloc_zone_pressure_relief(nil,0)
            autoreleasepool{build()}
            NSApp.activate(ignoringOtherApps:true)
        }catch{let a=NSAlert(error:error);a.runModal();NSApp.terminate(nil)}
    }
    func load()throws{
        let prefs=UserDefaults.standard
        let scale=prefs.double(forKey:"native-text-scale");interfaceFontScale=scale>0 ? CGFloat(max(0.8,min(1.45,scale))) : 1
        compactInterface=prefs.bool(forKey:"native-compact")
        for u in [resources.appendingPathComponent("launcher.json"),ProcessInfo.processInfo.environment["BISTRO_LAUNCHER_CONFIG"].map{URL(fileURLWithPath:$0)} ?? home.appendingPathComponent("Library/Application Support/SLM Bistro/launcher.json")]{
            if let data=try? Data(contentsOf:u),let d=try? JSONSerialization.jsonObject(with:data) as? [String:Any]{config.merge(d){_,b in b}}
        }
        source=string(config["source"]);if source.isEmpty{source=resources.appendingPathComponent("app").path}
        python=string(config["python"]);if python.isEmpty{python=source+"/local_mlx/.venv/bin/python"}
        if let folder=(config["env"] as? [String:String])?["BISTRO_SETTINGS_DIR"]{settingsURL=URL(fileURLWithPath:(folder as NSString).expandingTildeInPath)}
        for base in [resources.appendingPathComponent("fonts")]{
            for u in (try? fm.contentsOfDirectory(at:base,includingPropertiesForKeys:nil)) ?? [] where ["ttf","otf"].contains(u.pathExtension){CTFontManagerRegisterFontsForURL(u as CFURL,.process,nil)}
        }
        let schema=resources.appendingPathComponent("native-schema")
        func read(_ name:String)throws->Any{try JSONSerialization.jsonObject(with:Data(contentsOf:schema.appendingPathComponent(name)))}
        guard let manifest=try read("manifest.json") as? [String:[String]] else{throw NSError(domain:"Bistro.Layout",code:1,userInfo:[NSLocalizedDescriptionKey:"Invalid interface manifest"])}
        for name in manifest["component_files"] ?? []{try autoreleasepool{guard let entries=try read(name) as? [[String:Any]] else{return};for entry in entries{let c=Component(entry);components[c.id]=c}}}
        guard let root=Node(try read("layout.json")) else{throw NSError(domain:"Bistro.Layout",code:1,userInfo:[NSLocalizedDescriptionKey:"Invalid interface layout"])}
        layout=root
        func index(_ n:Node){nodes[n.id]=n;for c in n.children ?? []{index(c)}};index(layout)
        for name in manifest["function_files"] ?? []{try autoreleasepool{guard let entries=try read(name) as? [[String:Any]] else{return};for entry in entries{functions[entry["id"] as! Int]=entry}}}
        for name in manifest["dependency_files"] ?? []{try autoreleasepool{if let entries=try read(name) as? [[String:Any]]{deps.append(contentsOf:entries)}}}
        uiTables=try read("ui_tables.json") as? [String:Any] ?? [:]
        qpTable=try read("qp_table.json") as? [String:Any] ?? [:];qpGroups=try read("qp_groups.json") as? [String] ?? []
        if let mode=prefs.string(forKey:"native-advisor"),["off","advise","auto"].contains(mode),let field=components.values.first(where:{$0.elem=="nx-adv-mode"}){field.value=mode+"~quiet"}
        try? fm.createDirectory(at:settingsURL,withIntermediateDirectories:true)
        syncWorkspace(initial:true)
    }
    func build(){
        window=NSWindow(contentRect:NSRect(x:0,y:0,width:1350,height:900),styleMask:[.titled,.closable,.miniaturizable,.resizable],backing:.buffered,defer:false);window.title="SLM Bistro";window.minSize=NSSize(width:820,height:600);window.center();window.backgroundColor=panelColor
        let host=Surface();host.layer?.borderWidth=0;window.contentView=host;root=stack();root.edgeInsets=NSEdgeInsets(top:12,left:20,bottom:12,right:20);host.addSubview(root)
        NSLayoutConstraint.activate([root.leadingAnchor.constraint(equalTo:host.leadingAnchor),root.trailingAnchor.constraint(equalTo:host.trailingAnchor),root.topAnchor.constraint(equalTo:host.topAnchor),root.bottomAnchor.constraint(equalTo:host.bottomAnchor)])
        let mast=stack(.horizontal,8);let banner=Banner(source:source);self.banner=banner;banner.heightAnchor.constraint(equalToConstant:90).isActive=true;mast.addArrangedSubview(banner);banner.layer?.speed=UserDefaults.standard.bool(forKey:"native-still") ? 0 : 1
        let accounts=stack(.vertical,4);let voyage=label("Foretaste Worlds of Cyber-Communist Ease via Free & Open Models!",11);add(voyage,to:accounts);let actions=stack(.horizontal,4)
        for (title,pop) in [("Hugging Face","nx-pop-hf"),("OpenRouter","nx-pop-or"),("Keys","nx-pop-keys"),("⚙","nx-pop-prefs")]{actions.addArrangedSubview(button(title){self.openDialog(pop)})};add(actions,to:accounts);mast.addArrangedSubview(accounts);accounts.widthAnchor.constraint(equalToConstant:350).isActive=true;banner.widthAnchor.constraint(greaterThanOrEqualToConstant:600).isActive=true;add(mast,to:root)
        telemetry.font=mono(11);telemetry.textColor=parchment;telemetry.drawsBackground=true;telemetry.backgroundColor=barColor;telemetry.stringValue="RAM · sampling    ·    no model loaded";telemetry.toolTip="Open the live process and system monitor";let click=NSClickGestureRecognizer(target:self,action:#selector(openMonitor));telemetry.addGestureRecognizer(click);add(telemetry,to:root)
        for c in components.values.filter({$0.type=="tabitem"}).sorted(by:{$0.id<$1.id}){let b=button(string(c.props["label"])){[weak self] in self?.select(c.id)};b.font=font("BistroNeueral-Bold",13);(b as? BistroButton)?.appearanceStyle = .tab;tabs.addArrangedSubview(b);tabButtons[c.id]=b}
        tabs.distribution = .fillProportionally;add(tabs,to:root)
        if let shared=components.values.first(where:{$0.elem=="nx-shared-model"}),let n=nodes[shared.id],let v=render(n){add(v,to:root)}
        let s=scroll(content);add(s,to:root);s.setContentHuggingPriority(.defaultLow,for:.vertical);s.heightAnchor.constraint(greaterThanOrEqualToConstant:180).isActive=true
        status.font=mono(10);status.textColor=ink;add(status,to:root)
        select(activeTab);menu();window.makeKeyAndOrderFront(nil)
        monitorTimer=Timer.scheduledTimer(withTimeInterval:2,repeats:true){[weak self] _ in self?.sample()};sample()
        activityTimer=Timer.scheduledTimer(withTimeInterval:0.7,repeats:true){[weak self] _ in self?.pollActivity()};pollActivity()
        backupTimer=Timer.scheduledTimer(withTimeInterval:10,repeats:true){[weak self] _ in self?.pollBackups()}
        workspaceTimer=Timer.scheduledTimer(withTimeInterval:2,repeats:true){[weak self] _ in self?.syncWorkspace(initial:false)}
        if !string(readState("course-library.json")["active"]).isEmpty,let resume=functions.values.first(where:{(($0["course"] as? [String:Any])?["op"] as? String)=="resume"}),let id=resume["id"] as? Int{DispatchQueue.main.async{self.run(id)}}
        if ProcessInfo.processInfo.environment["BISTRO_NATIVE_TEST_PLAN"] != nil{DispatchQueue.main.asyncAfter(deadline:.now()+1){self.testPlan()}}
        if let path=ProcessInfo.processInfo.environment["BISTRO_NATIVE_CAPTURE"]{DispatchQueue.main.asyncAfter(deadline:.now()+3){self.capture(path)}}
    }
    func add(_ v:NSView,to s:NSStackView){s.addArrangedSubview(v);if s.orientation == .vertical{v.widthAnchor.constraint(equalTo:s.widthAnchor,constant:-(s.edgeInsets.left+s.edgeInsets.right)).isActive=true}}
    func retain(_ object:AnyObject){retained[currentOwner,default:[]].append(object)}
    func hydrate(_ c:Component){
        guard !c.hydrated else{return};let chunk=c.id/100
        if detailCache[chunk]==nil {
            let file=resources.appendingPathComponent(String(format:"native-schema/detail-%03d.json",chunk))
            guard let data=try? Data(contentsOf:file),let items=(try? JSONSerialization.jsonObject(with:data)) as? [[String:Any]] else{status.stringValue="Interface details are unavailable for component \(c.id).";return}
            var indexed:[Int:[String:Any]]=[:];for item in items{if let id=item["id"] as? Int{indexed[id]=item["props"] as? [String:Any] ?? [:]}};detailCache[chunk]=indexed
        }
        c.hydrate(detailCache[chunk]?[c.id] ?? [:])
        if !detailClearScheduled {detailClearScheduled=true;DispatchQueue.main.async{self.detailCache.removeAll();self.detailClearScheduled=false}}
    }
    func button(_ text:String,_ fn:@escaping ()->Void)->NSButton{let b=BistroButton(title:text,target:nil,action:nil);let a=Click(fn);retain(a);b.target=a;b.action=#selector(Click.fire);b.bezelStyle = .smallSquare;b.font=font();b.contentTintColor=ink;return b}
    func bind(_ c:Component,_ v:NSView,_ getter:(()->Any)?=nil)->NSView{mounted[c.id]=v;v.identifier=NSUserInterfaceItemIdentifier("component-\(c.id)");v.toolTip=plainText(string(c.props["info"]));if let g=getter{getters[c.id]=g};return v}
    func wrap(_ c:Component,_ v:NSView)->NSView{
        let s=stack(.vertical,4);s.edgeInsets=NSEdgeInsets(top:5,left:8,bottom:7,right:8)
        s.wantsLayer=true;s.layer?.backgroundColor=barColor.cgColor;s.layer?.borderWidth=1;s.layer?.borderColor=line.cgColor
        if c.props["show_label"] as? Bool != false,!string(c.props["label"]).isEmpty{let l=label(string(c.props["label"]).uppercased(),12);l.font=font("BebasNeue-Regular",15);l.textColor=NSColor(srgbRed:0.87,green:0.82,blue:0.70,alpha:1);l.toolTip=plainText(string(c.props["info"]));add(l,to:s)}
        add(v,to:s);wrappers[c.id]=s;return s
    }
    func select(_ id:Int){
        let previous=activeTab;activeTab=id;rebuilding=true;defer{rebuilding=false}
        for (tab,b) in tabButtons{b.state=tab==id ? .on : .off;b.needsDisplay=true}
        // Each tab owns its views; only one module is instantiated. Values outlive view eviction.
        for (i,get) in getters{components[i]?.value=get()}
        for v in content.arrangedSubviews{content.removeArrangedSubview(v);v.removeFromSuperview()}
        if let node=nodes[previous]{
            func evict(_ n:Node){mounted.removeValue(forKey:n.id);wrappers.removeValue(forKey:n.id);getters.removeValue(forKey:n.id);grids.removeValue(forKey:n.id);combos.removeValue(forKey:n.id);retained.removeValue(forKey:n.id);components[n.id]?.evictDetails();for k in n.children ?? []{evict(k)}}
            evict(node)
        }
        if let n=nodes[id],let v=render(n){add(v,to:content)}
        DispatchQueue.main.asyncAfter(deadline:.now()+0.1){malloc_zone_pressure_relief(nil,0)}
    }
    func render(_ n:Node,dialog:Bool=false)->NSView?{
        guard let c=components[n.id] else{return nil}
        currentOwner=c.id;retained.removeValue(forKey:c.id)
        guard c.visible else{return nil}
        if c.classes.contains("nx-dialog") || c.classes.contains("nx-pop"){if !dialog{return nil}}
        let kids=n.children ?? []
        if ["timer","state","tabs"].contains(c.type){return nil}
        hydrate(c)
        if ["form","row","column","group","tabitem"].contains(c.type){
            let horizontal=(c.type=="row" && kids.count>1) || (c.type=="form" && kids.count>1)
            let s=stack(horizontal ? .horizontal : .vertical,horizontal ? 8 : 6)
            if c.elem=="nx-shared-model" || c.classes.contains("nx-recipe-row") {s.wantsLayer=true;s.layer?.backgroundColor=NSColor(srgbRed:0.125,green:0.086,blue:0.10,alpha:1).cgColor;s.layer?.borderColor=gilt.withAlphaComponent(0.5).cgColor;s.layer?.borderWidth=1;s.edgeInsets=NSEdgeInsets(top:6,left:8,bottom:6,right:8)}
            var vs:[NSView]=[]
            for child in kids{if let v=render(child){s.addArrangedSubview(v);vs.append(v)}}
            if vs.isEmpty{return nil}
            if horizontal{
                let weights=kids.compactMap{components[$0.id]}.filter{$0.visible}.map{($0.props["scale"] as? CGFloat) ?? 1}
                if !vs.isEmpty{for (i,v) in vs.enumerated(){v.setContentCompressionResistancePriority(.defaultLow,for:.horizontal);if i>0{let ratio=(i<weights.count ? max(1,weights[i]):1)/max(1,weights.first ?? 1);let con=v.widthAnchor.constraint(equalTo:vs[0].widthAnchor,multiplier:ratio);con.priority = .defaultHigh;con.isActive=true}}}
            }else{for v in vs{v.widthAnchor.constraint(equalTo:s.widthAnchor,constant:-(s.edgeInsets.left+s.edgeInsets.right)).isActive=true}}
            return bind(c,s)
        }
        if c.type=="accordion"{
            let s=stack(.vertical,3);let b=button(plainText(string(c.props["label"])).uppercased()){ };(b as? BistroButton)?.appearanceStyle = .accordion;b.font=font("BistroNeueral-Bold",12);b.setButtonType(.onOff);b.state=c.props["open"] as? Bool == true ? .on : .off;add(b,to:s)
            var child:NSStackView?
            func reveal(){c.update("open",b.state == .on);if b.state == .on && child == nil{let v=stack();for k in kids{if let x=self.render(k){self.add(x,to:v)}};self.add(v,to:s);child=v};child?.isHidden=b.state != .on}
            currentOwner=c.id;let a=Click{reveal()};retain(a);b.target=a;b.action=#selector(Click.fire);reveal();return bind(c,s)
        }
        if c.type=="button"{let b=button(string(c.value)){[weak self] in self?.fire(c.id,"click")};b.isEnabled=c.props["interactive"] as? Bool != false;if let styled=b as? BistroButton{if string(c.props["variant"])=="primary"{styled.appearanceStyle = .primary}else if string(c.props["variant"])=="stop"{styled.appearanceStyle = .stop}};return bind(c,b)}
        if c.type=="checkbox"{let b=NSButton(checkboxWithTitle:string(c.props["label"]),target:nil,action:nil);b.state=(c.value as? Bool == true) ? .on : .off;b.font=font();b.isEnabled=c.props["interactive"] as? Bool != false;let a=Click{self.set(c.id,b.state == .on,user:true)};retain(a);b.target=a;b.action=#selector(Click.fire);return bind(c,b,{b.state == .on})}
        if c.type=="checkboxgroup" || (c.type=="dropdown" && c.props["multiselect"] as? Bool == true){
            let s=stack(.vertical,2);let items=choices(c.props["choices"]);var buttons:[(NSButton,Any)]=[]
            if items.count>12 {
                let list=NativeMultiSelect(items:items,selected:c.value as? [Any] ?? [],enabled:c.props["interactive"] as? Bool != false)
                list.onChange={[weak self] values in self?.set(c.id,values,user:true)};retain(list)
                return wrap(c,bind(c,list.view,{list.value}))
            }
            for choice in items{let value=choice.1;let b=NSButton(checkboxWithTitle:choice.0,target:nil,action:nil);b.state=(c.value as? [Any] ?? []).contains{NSObjectEqual($0,value)} ? .on : .off;b.isEnabled=c.props["interactive"] as? Bool != false;buttons.append((b,value));let a=Click{self.set(c.id,buttons.filter{$0.0.state == .on}.map{$0.1},user:true)};retain(a);b.target=a;b.action=#selector(Click.fire);s.addArrangedSubview(b)}
            _=bind(c,s,{buttons.filter{$0.0.state == .on}.map{$0.1}});return wrap(c,s)
        }
        if c.type=="radio"{
            let items=choices(c.props["choices"]),s=stack(items.count>4 ? .vertical : .horizontal,8);var buttons:[(NSButton,Any)]=[]
            for item in items {
                let b=NSButton(radioButtonWithTitle:item.0,target:nil,action:nil);b.font=font();b.state=NSObjectEqual(item.1,c.value) ? .on : .off;b.isEnabled=c.props["interactive"] as? Bool != false;buttons.append((b,item.1));s.addArrangedSubview(b)
                let action=Click{for (other,value) in buttons{other.state=NSObjectEqual(value,item.1) ? .on : .off};self.set(c.id,item.1,user:true)};retain(action);b.target=action;b.action=#selector(Click.fire)
            }
            return wrap(c,bind(c,s,{buttons.first(where:{$0.0.state == .on})?.1 ?? c.value}))
        }
        if c.type=="dropdown"{
            let items=choices(c.props["choices"])
            let f=NSComboBox();f.isEditable=true;f.completes=true;f.font=mono();f.isEnabled=c.props["interactive"] as? Bool != false
            let d=NativeComboDelegate(f,c,items){[weak self] value in self?.set(c.id,value,user:true)};retain(d);combos[c.id]=d;f.usesDataSource=true;f.dataSource=d;f.delegate=d;f.stringValue=d.title(c.value)
            return wrap(c,bind(c,f,{d.resolve()}))
        }
        if c.type=="slider"{
            let s=stack(.horizontal,8);let lo=(c.props["minimum"] as? Double) ?? 0,hi=(c.props["maximum"] as? Double) ?? 1
            let slider=NSSlider(value:(c.value as? Double) ?? lo,minValue:lo,maxValue:hi,target:nil,action:nil);slider.isContinuous=true;slider.trackFillColor=teal;slider.isEnabled=c.props["interactive"] as? Bool != false
            let number=NSTextField(string:string(c.value));number.font=mono();number.isEditable=c.props["interactive"] as? Bool != false;number.widthAnchor.constraint(equalToConstant:75).isActive=true
            let step=(c.props["step"] as? Double) ?? 0.01
            let a=Click{let v=(slider.doubleValue/step).rounded()*step;number.doubleValue=v;self.set(c.id,v,user:true)};retain(a);slider.target=a;slider.action=#selector(Click.fire)
            let d=FieldDelegate{_,_ in slider.doubleValue=number.doubleValue;self.set(c.id,number.doubleValue,user:true)};retain(d);number.delegate=d;s.addArrangedSubview(slider);s.addArrangedSubview(number);slider.widthAnchor.constraint(greaterThanOrEqualToConstant:65).isActive=true
            return wrap(c,bind(c,s,{number.doubleValue}))
        }
        if c.type=="textbox" || c.type=="number" || c.type=="code"{
            let multiline=(c.props["lines"] as? Int ?? 1)>1 || c.type=="code"
            if multiline{let text=NSTextView();text.string=string(c.value);text.font=mono();text.textColor=ink;text.backgroundColor=panelColor;text.isRichText=false;text.isEditable=c.props["interactive"] as? Bool != false
                let d=FieldDelegate{v,_ in self.set(c.id,v,user:true,submit:false)};text.delegate=d;retain(d)
                let s=NSScrollView();s.documentView=text;s.hasVerticalScroller=true;s.heightAnchor.constraint(equalToConstant:min(220,CGFloat(c.props["lines"] as? Int ?? 4)*19+20)).isActive=true;text.isVerticallyResizable=true;text.isHorizontallyResizable=false;text.autoresizingMask = .width;text.textContainer?.widthTracksTextView=true
                return wrap(c,bind(c,s,{text.string}))
            }
            let f:NSTextField=c.props["type"] as? String == "password" ? NSSecureTextField() : NSTextField();f.stringValue=string(c.value);f.font=mono();f.textColor=ink;f.backgroundColor=panelColor;f.isEditable=c.props["interactive"] as? Bool != false;f.placeholderString=string(c.props["placeholder"])
            let d=FieldDelegate{v,submit in let value:Any=c.type=="number" ? (Double(string(v)).map{$0 as Any} ?? null) : v;self.set(c.id,value,user:true,submit:submit)};retain(d);f.delegate=d;return wrap(c,bind(c,f,{c.type=="number" ? (Double(f.stringValue).map{$0 as Any} ?? null) : f.stringValue}))
        }
        if c.type=="html" || c.type=="markdown"{
            let s=stack(.vertical,4)
            let raw=string(c.value)
            if raw.contains("nx-adv-seg") {renderPreferences(into:s);return bind(c,s)}
            if raw.contains("data-goto=\"PREFS\"") {
                add(button("folders · compute · runtimes · libraries →"){
                    if let tab=self.components.values.first(where:{$0.type=="tabitem" && string($0.props["label"]).uppercased().contains("PREFS")}){self.select(tab.id);self.dialogs["nx-pop-prefs"]?.close()}
                },to:s);return bind(c,s)
            }
            if let payload=NativeMap.payload(in:raw){
                let view=NativeMap(payload:payload,search:raw.contains("mv-search")){[weak self] target,value in
                    guard let self=self,let field=self.components.values.first(where:{$0.elem==target}),
                          let data=try? JSONSerialization.data(withJSONObject:value),let text=String(data:data,encoding:.utf8) else{return}
                    self.set(field.id,text,user:true)
                }
                add(view,to:s);return bind(c,s)
            }
            if let regex=try? NSRegularExpression(pattern:"(?is)<svg\\b.*?</svg>"){
                for match in regex.matches(in:raw,range:NSRange(raw.startIndex...,in:raw)){
                    let svg=(raw as NSString).substring(with:match.range)
                    if let image=NSImage(data:Data(svg.utf8)){let v=NSImageView();v.image=image;v.imageScaling = .scaleProportionallyUpOrDown;v.heightAnchor.constraint(equalToConstant:min(300,max(35,image.size.height))).isActive=true;add(v,to:s)}
                }
            }
            if let regex=try? NSRegularExpression(pattern:#"(?is)<[^>]*data-nx-target=["']([^"']+)["'][^>]*data-nx-send='([^']+)'[^>]*>(.*?)</(?:span|g|div|button)>"#){
                for m in regex.matches(in:raw,range:NSRange(raw.startIndex...,in:raw)){
                    let ns=raw as NSString;let target=ns.substring(with:m.range(at:1)),payload=ns.substring(with:m.range(at:2)),title=plainText(ns.substring(with:m.range(at:3)))
                    if let field=self.components.values.first(where:{$0.elem==target}){let b=button(title.isEmpty ? "Select feature" : title){
                        if let data=payload.data(using:.utf8),var value=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any]{value["t"]=Date().timeIntervalSince1970*1000;if let d=try? JSONSerialization.data(withJSONObject:value),let text=String(data:d,encoding:.utf8){self.set(field.id,text,user:true)}}
                    };add(b,to:s)}
                }
            }
            htmlParameters(raw,s)
            let text=raw.contains("data-model-param=") ? "" : plainText(raw)
            if !text.isEmpty{let textLabel=label(text);if c.classes.contains("nx-context-word"){textLabel.font=font("FradleyBold",18);textLabel.textColor=NSColor(srgbRed:0.91,green:0.79,blue:0.47,alpha:1)};add(textLabel,to:s)}
            return bind(c,s)
        }
        if c.type=="dataframe"{
            let grid=DataGrid(value:c.value,headers:c.props["headers"] as? [String] ?? [],editable:c.props["interactive"] as? Bool == true);grids[c.id]=grid
            grid.onSelect={[weak grid] r,col in guard let grid=grid else{return};self.fire(c.id,"select",event:["index":[r,col],"value":col<grid.rows[r].count ? grid.rows[r][col]:null,"selected":true])}
            if c.props["interactive"] as? Bool == true{grid.onEdit={[weak grid] rows in guard let grid=grid else{return};self.set(c.id,["headers":grid.headers,"data":rows,"metadata":[:]],user:true)}}
            return wrap(c,bind(c,grid.view,{["headers":grid.headers,"data":grid.rows,"metadata":[:]]}))
        }
        if c.type=="chatbot"{
            let grid=DataGrid(value:chatRows(c.value),headers:["Role","Conversation"]);grids[c.id]=grid;grid.variableHeights=true;grid.table.tableColumns.first?.width=85;grid.table.tableColumns.last?.width=650
            grid.view.heightAnchor.constraint(greaterThanOrEqualToConstant:210).isActive=true;return wrap(c,bind(c,grid.view))
        }
        if ["file","image","audio","video","gallery"].contains(c.type){
            let s=stack();let name=label(fileName(c.value),11);add(name,to:s)
            if c.type=="image",let path=filePath(c.value),let image=NSImage(contentsOfFile:path){let v=NSImageView();v.image=image;v.imageScaling = .scaleProportionallyUpOrDown;v.heightAnchor.constraint(equalToConstant:160).isActive=true;add(v,to:s)}
            let b=button(c.props["interactive"] as? Bool == false ? "Save…" : "Choose files…"){
                if c.props["interactive"] as? Bool == false,let p=self.filePath(c.value){let save=NSSavePanel();save.nameFieldStringValue=(p as NSString).lastPathComponent;save.beginSheetModal(for:self.window){r in if r == .OK,let u=save.url{do{try fm.copyItem(at:URL(fileURLWithPath:p),to:u)}catch{self.error(error.localizedDescription)}}};return}
                let open=NSOpenPanel();open.canChooseDirectories=c.props["file_count"] as? String == "directory";open.allowsMultipleSelection=["multiple","directory"].contains(c.props["file_count"] as? String ?? "")
                open.beginSheetModal(for:self.window){r in if r == .OK{let files=open.urls.map{u -> [String:Any] in ["path":u.path,"orig_name":u.lastPathComponent,"meta":["_type":"gradio.FileData"]]};let v:Any=open.allowsMultipleSelection ? files : (files.first ?? [:]);let value:Any=c.type=="video" ? ["video":files.first ?? [:],"subtitles":null] : v;self.set(c.id,value,user:true);name.stringValue=open.urls.map{$0.lastPathComponent}.joined(separator:", ")}}
            };add(b,to:s);return wrap(c,bind(c,s))
        }
        return label("Unsupported component: \(c.type)")
    }
    func htmlParameters(_ raw:String,_ into:NSStackView){
        guard raw.contains("data-model-param="),let regex=try? NSRegularExpression(pattern:#"(?is)<label\b([^>]*)>(.*?)</label>"#) else{return}
        func attrs(_ source:String)->[String:String]{
            guard let r=try? NSRegularExpression(pattern:#"([\w-]+)=["']([^"']*)["']"#) else{return [:]}
            let ns=source as NSString;return Dictionary(r.matches(in:source,range:NSRange(source.startIndex...,in:source)).map{(ns.substring(with:$0.range(at:1)),plainText(ns.substring(with:$0.range(at:2))))},uniquingKeysWith:{$1})
        }
        func save(_ key:String,_ value:Any){
            guard let field=self.components.values.first(where:{$0.elem=="nx-model-parameters"}) else{return}
            var params=(string(field.value).data(using:.utf8).flatMap{try? JSONSerialization.jsonObject(with:$0) as? [String:Any]}) ?? [:];params[key]=value
            if let data=try? JSONSerialization.data(withJSONObject:params),let text=String(data:data,encoding:.utf8){self.set(field.id,text,user:true)}
        }
        for m in regex.matches(in:raw,range:NSRange(raw.startIndex...,in:raw)){
            let ns=raw as NSString,body=ns.substring(with:m.range(at:2));let properties=attrs(ns.substring(with:m.range(at:1)))
            guard let r=try? NSRegularExpression(pattern:#"(?is)<(input|select)\b([^>]*data-model-param=[^>]*)>"#),let control=r.firstMatch(in:body,range:NSRange(body.startIndex...,in:body)) else{continue}
            let block=body as NSString;let a=attrs(block.substring(with:control.range(at:2)));guard let key=a["data-model-param"] else{continue}
            let row=stack(.horizontal,8);let title=label(key);title.toolTip=properties["title"];row.addArrangedSubview(title)
            if a["type"]=="checkbox"{let b=NSButton(checkboxWithTitle:"",target:nil,action:nil);b.state=block.substring(with:control.range).contains("checked") ? .on:.off;let click=Click{save(key,b.state == .on)};retain(click);b.target=click;b.action=#selector(Click.fire);row.addArrangedSubview(b)}
            else if block.substring(with:control.range(at:1)).lowercased()=="select"{
                let b=NSPopUpButton();if let r=try? NSRegularExpression(pattern:#"(?is)<option([^>]*)>(.*?)</option>"#){for o in r.matches(in:body,range:NSRange(body.startIndex...,in:body)){let name=plainText(block.substring(with:o.range(at:2)));b.addItem(withTitle:name);if block.substring(with:o.range(at:1)).contains("selected"){b.selectItem(withTitle:name)}}};let click=Click{save(key,b.titleOfSelectedItem ?? "")};retain(click);b.target=click;b.action=#selector(Click.fire);row.addArrangedSubview(b)
            }else{
                let f=NSTextField(string:a["value"] ?? "");f.font=mono();let d=FieldDelegate{v,_ in save(key,a["type"]=="number" ? (Double(string(v)).map{$0 as Any} ?? null) : v)};retain(d);f.delegate=d;row.addArrangedSubview(f)
            }
            add(row,to:into)
        }
    }
    func chatRows(_ value:Any)->[[Any]]{(value as? [[String:Any]] ?? []).map{[string($0["role"]),plainText(string($0["content"]))]}}
    func filePath(_ value:Any)->String?{if let s=value as? String,!s.isEmpty{return s};if let d=value as? [String:Any]{return d["path"] as? String ?? filePath(d["video"] ?? null)};return nil}
    func fileName(_ value:Any)->String{filePath(value).map{($0 as NSString).lastPathComponent} ?? ""}
    func set(_ id:Int,_ value:Any,user:Bool,submit:Bool=false){guard let c=components[id] else{return};let changed = !NSObjectEqual(c.value,value);c.value=value;if changed{fire(id,"change");if user{fire(id,"input")}};if submit{fire(id,"submit")}}
    func apply(_ id:Int,_ value:Any){
        guard let c=components[id] else{return}
        let before=c.value
        if let update=value as? [String:Any],update["__type__"] as? String == "update"{for (k,v) in update where k != "__type__"{c.update(k,v)};if update.count==1{return}}
        else{c.value=value}
        if components[id]?.type == "state"{return}
        // Gradio's change event also fires for a server-supplied value, while
        // its input event is reserved for an edit made by the user.
        defer{if !NSObjectEqual(before,c.value){fire(id,"change")}}
        if let update=value as? [String:Any],update["label"] != nil,
           let wrapper=wrappers[id] as? NSStackView,
           let title=wrapper.arrangedSubviews.first as? NSTextField {
            title.stringValue=string(c.props["label"]).uppercased()
        }
        if let update=value as? [String:Any],update["visible"] != nil {
            if !rebuildScheduled{rebuildScheduled=true;DispatchQueue.main.async{self.rebuildScheduled=false;self.select(self.activeTab);self.refreshDialogs()}}
        }
        guard let v=mounted[id] else{return}
        if let grid=grids[id]{grid.update(c.type=="chatbot" ? chatRows(c.value) : c.value,headers:c.props["headers"] as? [String]);return}
        if let f=v as? NSTextField,!(f is NSComboBox){f.stringValue=string(c.value);f.isEditable=c.props["interactive"] as? Bool != false;return}
        if let f=v as? NSComboBox,let d=combos[id]{d.items=choices(c.props["choices"]);f.reloadData();f.stringValue=d.title(c.value);f.isEnabled=c.props["interactive"] as? Bool != false;return}
        if let b=v as? NSButton{if c.type=="checkbox"{b.state=c.value as? Bool == true ? .on : .off}else{b.title=string(c.value)};b.isEnabled=c.props["interactive"] as? Bool != false;return}
        // Replace changed presentation in place. Keep the surrounding module and scroll position.
        let old=wrappers[id] ?? v
        if let n=nodes[id],let parent=old.superview as? NSStackView,let index=parent.arrangedSubviews.firstIndex(of:old){
            if let new=render(n){parent.removeArrangedSubview(old);old.removeFromSuperview();parent.insertArrangedSubview(new,at:index);if parent.orientation == .vertical{new.widthAnchor.constraint(equalTo:parent.widthAnchor,constant:-(parent.edgeInsets.left+parent.edgeInsets.right)).isActive=true}}
        }
        v.isHidden = !c.visible
    }
    func fire(_ id:Int,_ event:String,event data:[String:Any]?=nil){
        guard !rebuilding else{return}
        if event=="click",let c=components[id],c.elem.hasPrefix("nx-pk-"),c.elem.hasSuffix("-go"),let field=Int(c.elem.dropFirst(6).dropLast(3)){
            let open=NSOpenPanel();open.canChooseDirectories=true;open.canChooseFiles=true
            open.beginSheetModal(for:window){r in if r == .OK,let u=open.url{self.set(field,u.path,user:true);self.apply(field,u.path)}};return
        }
        for d in deps{let targets=d["targets"] as? [[Any]] ?? [];if targets.contains(where:{$0.count==2 && ($0[0] as? Int)==id && string($0[1])==event}){run(d["id"] as! Int,event:data)}}
    }
    func run(_ aid:Int,event:[String:Any]?=nil,forceBackend:Bool=false,done:@escaping ()->Void={}){
        guard let dep=deps.first(where:{$0["id"] as? Int==aid}),let meta=functions[aid] else{done();return}
        let ids=dep["inputs"] as? [Int] ?? [];let outputs=dep["outputs"] as? [Int] ?? []
        let values=ids.map{components[$0]?.type == "state" ? (savedState[String($0)] ?? components[$0]?.value ?? null) : (getters[$0]?() ?? components[$0]?.value ?? null)}
        if !forceBackend,meta["native_advisor"] is [String:Any],worker?.isRunning != true {
            if string(values.first).components(separatedBy:"~").first == "off" {
                if let box=outputs.first{apply(box,"")};chain(aid,success:true);done();return
            }
            do{try sendAdvisor(aid,values,done:done);return}
            catch{status.stringValue="Advisor: \(error.localizedDescription)"}
        }
        if meta["backend"] as? Bool == false{
            let js=string(dep["js"])
            if let range=js.range(of:"nx-[a-z-]+",options:.regularExpression){let name=String(js[range]);if js.contains("bistroOpen"){openDialog(name)}else if js.contains("bistroClose"){dialogs[name]?.close()}}
            chain(aid,success:true);done();return
        }
        if let table=uiTables[String(aid)] as? [String:Any],let first=values.first,
           !(string(meta["name"])=="on_recipe" && worker?.isRunning == true),
           let result=tableLookup(table,first){
            var vs=outputs.count==1 ? [result] : (result as? [Any] ?? [])
            // Match the host's protections for a user's dataset, model and learning rate.
            if string(meta["name"])=="on_trainer_type_change",values.count>=4,vs.count>=8 {
                let defaults=meta["mode_defaults"] as? [[Any]] ?? []
                if !defaults.contains(where:{$0.count>0 && NSObjectEqual($0[0],values[1])}){vs[5]=["__type__":"update"]}
                vs[6]=["__type__":"update"]
                let lr=(values[3] as? NSNumber)?.doubleValue
                if lr == nil || !defaults.contains(where:{$0.count>2 && abs((($0[2] as? NSNumber)?.doubleValue ?? .infinity)-lr!)<1e-12}){vs[7]=["__type__":"update"]}
            }
            for (id,v) in zip(outputs,vs){apply(id,v)};chain(aid,success:true);done();return
        }
        if string(meta["name"])=="on_plan_changed",worker?.isRunning != true,values.count>=3 {
            var plan:[String:Any] = ["act":values[2]]
            for (group,value) in zip(qpGroups,values.dropFirst(3)){plan[group]=value}
            let encoded=(try? JSONSerialization.data(withJSONObject:plan,options:.sortedKeys)).flatMap{String(data:$0,encoding:.utf8)} ?? "{}"
            let effective=(values[1] as? Bool == true) ? "plan:"+encoded : values[0]
            let rows=zip(qpGroups,values.dropFirst(3)).compactMap{group,value in tableLookup(qpTable,[group,value,values[2]])}
            if outputs.count==2,rows.count==qpGroups.count{apply(outputs[0],effective);apply(outputs[1],rows);chain(aid,success:true);done();return}
        }
        if string(meta["local"])=="menu_enabled"{for id in outputs{apply(id,["__type__":"update","interactive":!string(values.first).isEmpty])};chain(aid,success:true);done();return}
        if let e=components.values.first(where:{$0.elem=="nx-monitor-live"}),outputs.contains(e.id){openMonitor(nil);done();return}
        let localKinds:Set<String>=["select","parameters","runtime_options","add","template_description","local_scan","local_pick","folder","library_list","library_remove","library_poll","search","bookmark","use_result","course_action"]
        if !forceBackend,worker?.isRunning != true,localKinds.contains(string(meta["local"])) {
            do{try sendAdvisor(aid,values,done:done);return}
            catch{status.stringValue="Interface action: \(error.localizedDescription)"}
        }
        if !advisorPending.isEmpty {
            afterAdvisors.append{[weak self] ok in if ok{self?.run(aid,event:event,forceBackend:forceBackend,done:done)}else{done()}}
            return
        }
        let kinds=(dep["targets"] as? [[Any]] ?? []).compactMap{$0.count>1 ? string($0[1]):nil}
        if worker?.isRunning != true && !kinds.contains("click") && !kinds.contains("submit") && !kinds.contains("select") && dep["trigger_after"] is NSNull {
            if deferred[aid] == nil{deferredOrder.append(aid)}
            deferred[aid]=values;done();return
        }
        if !deferredOrder.isEmpty {
            let work=deferredOrder.compactMap{key in deferred[key].map{(key,$0)}}
            deferred.removeAll();deferredOrder.removeAll()
            flushDeferred(work,index:0){[weak self] ok in
                guard let self=self else{return}
                if ok{self.run(aid,event:event,forceBackend:true,done:done)}else{done()}
            }
            return
        }
        sendBackend(aid,values:values,event:event,keep:false){_ in done()}
    }
    func flushDeferred(_ work:[(Int,[Any])],index:Int,done:@escaping(Bool)->Void){
        guard index<work.count else{done(true);return}
        let (aid,values)=work[index]
        sendBackend(aid,values:values,event:nil,keep:true){[weak self] ok in
            guard let self=self else{return}
            if ok{self.flushDeferred(work,index:index+1,done:done)}else{done(false)}
        }
    }
    func sendBackend(_ aid:Int,values:[Any],event:[String:Any]?,keep:Bool,done:@escaping(Bool)->Void){
        guard let meta=functions[aid] else{done(false);return}
        do{
            try startWorker();idleTimer?.invalidate()
            let id=UUID().uuidString
            pending[id]=PendingRequest(action:aid,completion:done)
            var query:[String:Any] = ["id":id,"session":sid,"action":aid,"values":values,
                "state":savedState,"course_state":courseState,
                "expected":[string(meta["name"]),(meta["inputs"] as? [Int] ?? []).count,(meta["outputs"] as? [Int] ?? []).count],"keep":keep]
            if let event=event{query["event_data"]=event}
            do{var bytes=try JSONSerialization.data(withJSONObject:query);bytes.append(10);try input?.write(contentsOf:bytes)}
            catch{pending.removeValue(forKey:id);throw error}
            status.stringValue=string(meta["name"])+"…"
        }catch{self.error(error.localizedDescription);done(false)}
    }
    func chain(_ aid:Int,success:Bool){
        for d in deps where d["trigger_after"] as? Int == aid{
            if d["trigger_only_on_success"] as? Bool == true && !success{continue}
            if d["trigger_only_on_failure"] as? Bool == true && success{continue}
            run(d["id"] as! Int)
        }
    }
    func startWorker()throws{
        if worker?.isRunning == true{return}
        let p=Process();p.executableURL=URL(fileURLWithPath:python);p.arguments=["-B","-u","-m","bistro_local.native_ui_worker"]
        var env=ProcessInfo.processInfo.environment;env.merge(config["env"] as? [String:String] ?? [:]){_,b in b};env["PYTHONDONTWRITEBYTECODE"]="1";env["BISTRO_PARENT_PID"]=String(ProcessInfo.processInfo.processIdentifier);env["BISTRO_NATIVE_UI"]="1";env["BISTRO_NATIVE_SCHEMA"]=resources.appendingPathComponent("interface.json").path
        env.removeValue(forKey:"BISTRO_UI_BACKEND")
        env["PYTHONPATH"]=[source,source+"/local_mlx",env["PYTHONPATH"] ?? ""].joined(separator:":");p.environment=env
        let ins=Pipe(),outs=Pipe();input=ins.fileHandleForWriting;p.standardInput=ins;p.standardOutput=outs
        let log=env["BISTRO_NATIVE_LOG"].map{URL(fileURLWithPath:$0)} ?? home.appendingPathComponent("Library/Logs/SLM Bistro/native.log")
        try fm.createDirectory(at:log.deletingLastPathComponent(),withIntermediateDirectories:true)
        if !fm.fileExists(atPath:log.path){fm.createFile(atPath:log.path,contents:nil)}
        let logHandle=try FileHandle(forWritingTo:log);try logHandle.seekToEnd();p.standardError=logHandle
        buffer=Data();outs.fileHandleForReading.readabilityHandler={[weak self] f in let data=f.availableData;guard !data.isEmpty else{f.readabilityHandler=nil;return};DispatchQueue.main.async{self?.receive(data)}}
        p.terminationHandler={[weak self] finished in DispatchQueue.main.async{
            guard let self=self,self.worker === finished else{return}
            self.worker=nil;self.input=nil
            let remaining=Array(self.pending.values);self.pending.removeAll()
            if !remaining.isEmpty{self.error("Execution process closed. See the native log for details.")}
            for request in remaining{self.chain(request.action,success:false);request.completion(false)}
        }}
        try p.run();worker=p
    }
    func startAdvisor()throws{
        if advisorProcess?.isRunning == true{return}
        let process=Process();process.executableURL=URL(fileURLWithPath:python)
        process.arguments=["-S","-B","-u","-m","bistro_local.native_advisor"]
        var env=ProcessInfo.processInfo.environment
        env.merge(config["env"] as? [String:String] ?? [:]){_,b in b}
        env["BISTRO_NATIVE_SCHEMA"]=resources.appendingPathComponent("interface.json").path
        env["PYTHONDONTWRITEBYTECODE"]="1"
        env["PYTHONPATH"]=[source,source+"/local_mlx"].joined(separator:":")
        env.removeValue(forKey:"BISTRO_UI_BACKEND")
        process.environment=env
        let ins=Pipe(),outs=Pipe();process.standardInput=ins;process.standardOutput=outs
        process.standardError=FileHandle.nullDevice;advisorInput=ins.fileHandleForWriting;advisorBuffer=Data()
        outs.fileHandleForReading.readabilityHandler={[weak self] file in
            let bytes=file.availableData
            if bytes.isEmpty{file.readabilityHandler=nil;return}
            DispatchQueue.main.async{self?.receiveAdvisor(bytes)}
        }
        process.terminationHandler={[weak self] finished in DispatchQueue.main.async{
            guard let self=self,self.advisorProcess === finished else{return}
            self.advisorProcess=nil;self.advisorInput=nil
            let remaining=Array(self.advisorPending.values);self.advisorPending.removeAll()
            if !remaining.isEmpty{self.error("Interface helper closed. The action was interrupted.")}
            for request in remaining{self.chain(request.action,success:false);request.completion()}
            let waiting=self.afterAdvisors;self.afterAdvisors.removeAll()
            for callback in waiting{callback(false)}
        }}
        try process.run();advisorProcess=process
    }
    func sendAdvisor(_ aid:Int,_ values:[Any],done:@escaping ()->Void)throws{
        advisorIdle?.invalidate();try startAdvisor()
        if advisorPending.isEmpty{advisorBatchFailed=false}
        let dep=deps.first{$0["id"] as? Int==aid}
        let targets=(dep?["targets"] as? [[Any]] ?? []).compactMap{$0.count>1 ? string($0[1]):nil}
        let coalesce=targets.contains("change") || targets.contains("input") || targets.contains("blur")
        let id=UUID().uuidString;advisorPending[id]=LightRequest(action:aid,coalesce:coalesce,completion:done)
        if coalesce{advisorLatest[aid]=id}
        do{
            var bytes=try JSONSerialization.data(withJSONObject:["id":id,"action":aid,"values":values,"session":sid,"course_state":courseState]);bytes.append(10)
            try advisorInput?.write(contentsOf:bytes)
        }catch{advisorPending.removeValue(forKey:id);throw error}
    }
    func receiveAdvisor(_ bytes:Data){
        advisorBuffer.append(bytes)
        while let end=advisorBuffer.firstIndex(of:10){
            let data=advisorBuffer.prefix(upTo:end);advisorBuffer.removeSubrange(...end)
            guard let item=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any],
                  let id=item["id"] as? String,let request=advisorPending.removeValue(forKey:id) else{continue}
            let aid=request.action
            if request.coalesce && advisorLatest[aid] != id{request.completion();continue}
            if request.coalesce{advisorLatest.removeValue(forKey:aid)}
            if let message=item["error"] as? String{
                advisorBatchFailed=true;error(message);chain(aid,success:false);request.completion();continue
            }
            mergeCourseState(item["course_state"])
            let outputs=functions[aid]?["outputs"] as? [Int] ?? []
            for (component,value) in zip(outputs,item["data"] as? [Any] ?? []){
                if components[component]?.type == "state"{
                    if let update=value as? [String:Any],update["__type__"] as? String == "update" {
                        if let new=update["value"]{savedState[String(component)]=new}
                    }else{savedState[String(component)]=value}
                }else{apply(component,value)}
            }
            chain(aid,success:true);request.completion()
        }
        if advisorPending.isEmpty{
            let waiting=afterAdvisors;afterAdvisors.removeAll()
            let succeeded = !advisorBatchFailed
            if !waiting.isEmpty{stopAdvisor()}
            for callback in waiting{callback(succeeded)}
            advisorIdle?.invalidate()
            advisorIdle=Timer.scheduledTimer(withTimeInterval:1.0,repeats:false){[weak self] _ in self?.stopAdvisor()}
        }
    }
    func stopAdvisor(){
        guard advisorPending.isEmpty else{return}
        advisorProcess=nil;try? advisorInput?.close();advisorInput=nil
    }
    func mergeCourseState(_ value:Any?){
        guard let incoming=value as? [String:Any] else{return}
        var working=courseState["working"] as? [String:Any] ?? [:]
        var revisions=courseState["revisions"] as? [String:Int] ?? [:]
        let received=incoming["working"] as? [String:Any] ?? [:]
        let incomingRevisions=incoming["revisions"] as? [String:Int] ?? [:]
        for (id,revision) in incomingRevisions where revision >= (revisions[id] ?? -1) {
            working[id]=received[id]
            revisions[id]=revision
        }
        courseState=["working":working,"revisions":revisions,"groups":incoming["groups"] ?? []]
    }
    func receive(_ bytes:Data){buffer.append(bytes);while let end=buffer.firstIndex(of:10){let data=buffer.prefix(upTo:end);buffer.removeSubrange(...end);guard let item=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any],let id=item["id"] as? String,let request=pending[id] else{continue};let aid=request.action;let e=string(item["event"])
        if e=="data"{let outputs=functions[aid]?["outputs"] as? [Int] ?? [];for (c,v) in zip(outputs,item["data"] as? [Any] ?? []){if components[c]?.type != "state"{apply(c,v)}}}
        if e=="end" || e=="error"{pending.removeValue(forKey:id);savedState=item["state"] as? [String:Any] ?? savedState;mergeCourseState(item["course_state"]);if e=="error"{error(string(item["message"]))}else{status.stringValue=""};chain(aid,success:e=="end");request.completion(e=="end");if item["sleep"] as? Bool == true{idleTimer=Timer.scheduledTimer(withTimeInterval:1,repeats:false){[weak self] _ in if self?.pending.isEmpty == true{self?.stopWorker()}}}}
    }}
    func stopWorker(){try? input?.close();input=nil;worker=nil}
    func error(_ text:String){status.stringValue=text;let a=NSAlert();a.messageText="Bistro";a.informativeText=text;a.beginSheetModal(for:window)}
    func refreshDialogs(){
        for (name,w) in dialogs where w.isVisible {
            guard let component=components.values.first(where:{$0.elem==name}),let node=nodes[component.id] else{continue}
            let offset=(w.contentView as? NSScrollView)?.contentView.bounds.origin ?? .zero
            func evict(_ n:Node){mounted.removeValue(forKey:n.id);wrappers.removeValue(forKey:n.id);getters.removeValue(forKey:n.id);grids.removeValue(forKey:n.id);combos.removeValue(forKey:n.id);retained.removeValue(forKey:n.id);components[n.id]?.evictDetails();for child in n.children ?? []{evict(child)}}
            evict(node);rebuilding=true
            if let view=render(node,dialog:true){let wrapper=scroll(view);w.contentView=wrapper;wrapper.contentView.scroll(to:offset);wrapper.reflectScrolledClipView(wrapper.contentView)}
            rebuilding=false
        }
    }
    func renderPreferences(into view:NSStackView){
        let title=label("Preferences",16);title.font=font("BebasNeue-Regular",18);add(title,to:view)
        let row=stack(.horizontal,8);row.addArrangedSubview(label("text size",12))
        let slider=NSSlider(value:Double(interfaceFontScale),minValue:0.8,maxValue:1.45,target:nil,action:nil);slider.widthAnchor.constraint(equalToConstant:125).isActive=true
        let size=Click{[weak self,weak slider] in guard let self=self,let slider=slider else{return};let next=CGFloat((slider.doubleValue/0.05).rounded()*0.05),ratio=next/interfaceFontScale;interfaceFontScale=next;UserDefaults.standard.set(Double(next),forKey:"native-text-scale");self.visitViews{v in
            if let field=v as? NSTextView,let f=field.font{field.font=NSFont(name:f.fontName,size:f.pointSize*ratio)}
            else if let control=v as? NSControl,let f=control.font{control.font=NSFont(name:f.fontName,size:f.pointSize*ratio)}
        }};retain(size);slider.target=size;slider.action=#selector(Click.fire);row.addArrangedSubview(slider);add(row,to:view)
        let advisor=stack(.horizontal,8);let titleAdvisor=label("advisor",12);titleAdvisor.toolTip="Suggest or apply compatible settings.";advisor.addArrangedSubview(titleAdvisor)
        let modes=["off","advise","auto"],seg=NSSegmentedControl(labels:["off","advise","auto"],trackingMode:.selectOne,target:nil,action:nil)
        let current=UserDefaults.standard.string(forKey:"native-advisor") ?? "advise";seg.selectedSegment=modes.firstIndex(of:current) ?? 1
        let change=Click{[weak self,weak seg] in guard let self=self,let seg=seg,seg.selectedSegment>=0 else{return};let mode=modes[seg.selectedSegment];UserDefaults.standard.set(mode,forKey:"native-advisor");if let field=self.components.values.first(where:{$0.elem=="nx-adv-mode"}){self.set(field.id,mode,user:true)}};retain(change);seg.target=change;seg.action=#selector(Click.fire);advisor.addArrangedSubview(seg);add(advisor,to:view)
        let display=stack(.horizontal,8);display.addArrangedSubview(label("motion",12))
        let motion=NSSegmentedControl(labels:["on","still"],trackingMode:.selectOne,target:nil,action:nil);motion.selectedSegment=UserDefaults.standard.bool(forKey:"native-still") ? 1 : 0
        let changeMotion=Click{[weak self,weak motion] in guard let self=self,let motion=motion else{return};let still=motion.selectedSegment==1;UserDefaults.standard.set(still,forKey:"native-still");self.banner?.layer?.speed=still ? 0 : 1;self.visitViews{($0 as? NativeMapCanvas)?.updateTimer()};self.activityView?.motionChanged()};retain(changeMotion);motion.target=changeMotion;motion.action=#selector(Click.fire);display.addArrangedSubview(motion)
        display.addArrangedSubview(label("density",12));let density=NSSegmentedControl(labels:["roomy","compact"],trackingMode:.selectOne,target:nil,action:nil);density.selectedSegment=compactInterface ? 1 : 0
        let changeDensity=Click{[weak self,weak density] in guard let self=self,let density=density else{return};let next=density.selectedSegment==1;if next != compactInterface{let ratio:CGFloat=next ? 0.75 : 4/3;compactInterface=next;UserDefaults.standard.set(next,forKey:"native-compact");self.visitViews{if let s=$0 as? NSStackView{s.spacing *= ratio}}}};retain(changeDensity);density.target=changeDensity;density.action=#selector(Click.fire);display.addArrangedSubview(density);add(display,to:view)
        let models=label("models",14);models.font=font("BebasNeue-Regular",15);add(models,to:view)
    }
    func visitViews(_ body:(NSView)->Void){
        func visit(_ v:NSView){body(v);for child in v.subviews{visit(child)}}
        if let v=window.contentView{visit(v)}
        for w in dialogs.values where w.isVisible{if let v=w.contentView{visit(v)}}
    }
    func openDialog(_ elem:String){
        if elem=="nx-operation-dialog"{automaticActivity="";openActivity();return}
        if elem=="nx-quant-delete-dialog",let field=components.values.first(where:{$0.elem=="nx-quant-delete-pending"}) {
            let item=readState("quantization-deletion.json")
            func escaped(_ s:String)->String{s.replacingOccurrences(of:"&",with:"&amp;").replacingOccurrences(of:"<",with:"&lt;").replacingOccurrences(of:">",with:"&gt;")}
            field.value="Verified quantized output: "+escaped(string(item["output"]))+"<br>Delete original "+escaped(string(item["source"]))+"?"
        }
        if let w=dialogs[elem]{w.makeKeyAndOrderFront(nil);return}
        guard let c=components.values.first(where:{$0.elem==elem}),let node=nodes[c.id],let view=render(node,dialog:true) else{return}
        let w=NSWindow(contentRect:NSRect(x:0,y:0,width:960,height:650),styleMask:[.titled,.closable,.resizable],backing:.buffered,defer:false);w.title=elem.replacingOccurrences(of:"nx-",with:"").replacingOccurrences(of:"-dialog",with:"").capitalized;w.delegate=self;w.isReleasedWhenClosed=false;w.backgroundColor=panelColor;w.contentView=scroll(view);w.center();dialogs[elem]=w;w.makeKeyAndOrderFront(nil)
    }
    func readState(_ name:String)->[String:Any]{
        guard let data=try? Data(contentsOf:settingsURL.appendingPathComponent(name)),let value=try? JSONSerialization.jsonObject(with:data) as? [String:Any] else{return [:]};return value
    }
    func syncWorkspace(initial:Bool){
        let files=["workspace.json","library.json","favorites.json","model-catalog.json","settings.json","course-library.json"]
        let signature=files.map{name -> String in
            let attributes=(try? fm.attributesOfItem(atPath:settingsURL.appendingPathComponent(name).path)) ?? [:]
            return "\(name):\((attributes[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0):\(attributes[.size] ?? 0)"
        }.joined(separator:"|")
        if !initial && signature==workspaceSignature{return};workspaceSignature=signature
        let workspace=readState("workspace.json"),id=string(workspace["id"]),repo=string(workspace["repo"]),settings=readState("settings.json")
        var modelChoices:[[Any]]=[],seen=Set<String>()
        func append(_ name:String,_ value:String){guard !value.isEmpty,seen.insert(value).inserted else{return};modelChoices.append([name.isEmpty ? value : name,value])}
        for name in ["library.json","favorites.json"] {for item in readState(name)["items"] as? [[String:Any]] ?? [] {
            let kind=string(item["kind"]),value=string(item["id"]);guard kind=="model" || kind=="adapter" else{continue}
            let fallback=value.split(separator:"/").last.map(String.init) ?? value;append(string(item["name"]).isEmpty ? fallback : string(item["name"]),value)
        }}
        for item in settings["local_models"] as? [[String:Any]] ?? [] {
            let kind=string(item["kind"]).isEmpty ? "model" : string(item["kind"]),value=string(item["path"]);guard kind=="model" || kind=="adapter" else{continue}
            append(string(item["name"]).isEmpty ? (value as NSString).lastPathComponent : string(item["name"]),value)
        }
        var catalog=readState("model-catalog.json")["models"] as? [[String]] ?? []
        if catalog.isEmpty,let data=try? Data(contentsOf:resources.appendingPathComponent("native-schema/catalog.json")),let saved=(try? JSONSerialization.jsonObject(with:data)) as? [[String]]{catalog=saved}
        for item in catalog where item.count>=2{append(item[0],item[1])}
        let prior=rebuilding;rebuilding=true;defer{rebuilding=prior}
        if let menu=components.values.first(where:{$0.elem=="nx-model-chooser"}){let selection:Any=id.isEmpty ? null : id as Any;apply(menu.id,["__type__":"update","choices":modelChoices,"value":selection])}
        if let load=components.values.first(where:{$0.elem=="nx-load-action"}){apply(load.id,["__type__":"update","interactive":!id.isEmpty])}
        if initial || workspaceSelection != id {
            if let meta=functions.values.first(where:{string($0["local"])=="library_poll"}),let outputs=meta["outputs"] as? [Int],let roles=meta["roles"] as? [String],outputs.count>=roles.count+2 {
                for (role,component) in zip(roles,outputs.dropFirst(2)){apply(component,role=="inference_repo" ? id : repo)}
            }
            workspaceSelection=id
        }
        if initial,let options=workspace["runtime_options"] as? [String:Any],let loader=functions.values.first(where:{string($0["name"])=="on_load_model"}),let ids=loader["inputs"] as? [Int],let names=loader["names"] as? [String] {
            let mapping=["dt":"dtype_choice","qt":"quant_choice","l_mode":"load_mode","a_impl":"attn_impl","r_mode":"rope_mode","r_fac":"rope_factor"]
            for (component,name) in zip(ids,names){if let key=mapping[name],let value=options[key]{apply(component,value)}}
            if let quant=options["quant_choice"],!string(quant).hasPrefix("plan:"),let plan=functions.values.first(where:{string($0["name"])=="on_plan_changed"}),let first=(plan["inputs"] as? [Int])?.first{apply(first,quant)}
        }
        let library=readState("course-library.json"),courses=library["courses"] as? [String:[String:Any]] ?? [:],active=string(library["active"])
        let courseChoices:[[Any]]=[["Not recording",""]]+courses.values.map{[string($0["title"]),string($0["id"]) ] as [Any]}
        if let chooser=components.values.first(where:{$0.elem=="nx-course-chooser"}){apply(chooser.id,["__type__":"update","choices":courseChoices,"value":active])}
    }
    func openActivity(){
        if let w=dialogs["nx-operation-dialog"]{activityView?.update(readState("operation.json"));w.makeKeyAndOrderFront(nil);return}
        let view=NativeOperationView(frame:.zero);activityView=view;view.update(readState("operation.json"))
        let w=NSWindow(contentRect:NSRect(x:0,y:0,width:760,height:330),styleMask:[.titled,.closable,.resizable],backing:.buffered,defer:false)
        w.title="Operation";w.delegate=self;w.isReleasedWhenClosed=false;w.backgroundColor=panelColor;w.contentView=view;w.center();dialogs["nx-operation-dialog"]=w;w.makeKeyAndOrderFront(nil)
    }
    func pollActivity(){
        let value=readState("operation.json"),job=string(value["id"]),state=string(value["status"])
        if !job.isEmpty {
            lastActivity=job
            activityView?.update(value)
            let pid=(value["pid"] as? NSNumber)?.int32Value ?? 0
            let alive=pid>0 && kill(pid,0)==0
            let started=(value["started"] as? NSNumber)?.doubleValue ?? 0
            if state=="running",value["foreground"] as? Bool != false,alive,Date().timeIntervalSince1970-started>0.65,job != closedActivity {
                if dialogs["nx-operation-dialog"]?.isVisible != true{automaticActivity=job;openActivity()}
                else if !automaticActivity.isEmpty{automaticActivity=job}
            }
            if state=="done",automaticActivity==job,scheduledActivityClose != job {
                scheduledActivityClose=job
                DispatchQueue.main.asyncAfter(deadline:.now()+0.9){[weak self] in
                    guard let self=self,self.lastActivity==job,string(self.readState("operation.json")["status"])=="done",self.automaticActivity==job else{return}
                    self.dialogs["nx-operation-dialog"]?.close()
                }
            }
        }
        let deletion=readState("quantization-deletion.json"),token=string(deletion["token"])
        if string(deletion["status"])=="pending",!token.isEmpty,token != observedDelete {observedDelete=token;openDialog("nx-quant-delete-dialog")}
    }
    func pollBackups(){
        guard worker?.isRunning != true,backupProcess?.isRunning != true,readState("settings.json")["course_hub_backup"] as? Bool == true else{return}
        let library=readState("course-library.json"),entries=library["courses"] as? [String:[String:Any]] ?? [:]
        let dirty=courseState["working"] as? [String:Any] ?? [:],now=Date().timeIntervalSince1970
        var due:[String]=[]
        for (id,entry) in entries where dirty[id]==nil {
            let folder=string(entry["folder"]);guard !folder.isEmpty else{continue}
            func read(_ name:String)->[String:Any]{let path=URL(fileURLWithPath:(folder as NSString).expandingTildeInPath).appendingPathComponent(name);return (try? Data(contentsOf:path)).flatMap{try? JSONSerialization.jsonObject(with:$0) as? [String:Any]} ?? [:]}
            let course=read("course.json"),options=course["options"] as? [String:Any] ?? [:],last=read("backup-status.json")
            guard course["schema"] as? String == "bistro-course/2",course["id"] as? String == id,options["backup"] as? Bool == true,
                  !(course["events"] as? [Any] ?? []).isEmpty else{continue}
            if let a=last["revision"],let b=course["saved_revision"],NSObjectEqual(a,b){continue}
            let lastTime=(last["time"] as? NSNumber)?.doubleValue ?? (course["created"] as? NSNumber)?.doubleValue ?? now
            let interval=(options["interval_minutes"] as? NSNumber)?.doubleValue ?? 15
            if now >= max(lastTime,backupAttempts[id] ?? 0)+interval*60{due.append(id)}
        }
        guard !due.isEmpty else{return}
        let previous=backupAttempts
        for id in due{backupAttempts[id]=now}
        let process=Process();process.executableURL=URL(fileURLWithPath:python);process.arguments=["-B","-u","-m","bistro_local.native_backup"]
        var env=ProcessInfo.processInfo.environment;env.merge(config["env"] as? [String:String] ?? [:]){_,b in b}
        env["PYTHONPATH"]=[source,source+"/local_mlx",env["PYTHONPATH"] ?? ""].joined(separator:":");env.removeValue(forKey:"BISTRO_UI_BACKEND");process.environment=env
        let input=Pipe();process.standardInput=input;process.standardOutput=FileHandle.nullDevice;process.standardError=FileHandle.nullDevice
        process.terminationHandler={[weak self] finished in DispatchQueue.main.async{if self?.backupProcess === finished{self?.backupProcess=nil}}}
        do{let payload=try JSONSerialization.data(withJSONObject:["course_state":courseState,"attempted":previous]);try process.run();backupProcess=process;try input.fileHandleForWriting.write(contentsOf:payload);try input.fileHandleForWriting.close()}
        catch{try? input.fileHandleForWriting.close();status.stringValue="Course backup: \(error.localizedDescription)"}
    }
    @objc func openMonitor(_ sender:Any?){
        let elem="native-monitor"
        if let w=dialogs[elem]{w.makeKeyAndOrderFront(nil);startMetrics();return}
        let v=NativeMonitorView(frame:.zero);monitorView=v
        let w=NSWindow(contentRect:NSRect(x:0,y:0,width:1160,height:390),styleMask:[.titled,.closable,.resizable],backing:.buffered,defer:false);w.title="Live system monitor";w.delegate=self;w.isReleasedWhenClosed=false;w.backgroundColor=panelColor;w.contentView=v;w.center();dialogs[elem]=w;w.makeKeyAndOrderFront(nil);startMetrics()
    }
    func startMetrics(){
        guard metrics?.isRunning != true else{return}
        let p=Process();p.executableURL=URL(fileURLWithPath:python);p.arguments=["-B","-u","-m","bistro_local.native_metrics"]
        var env=ProcessInfo.processInfo.environment;env.merge(config["env"] as? [String:String] ?? [:]){_,b in b};env["BISTRO_PARENT_PID"]=String(ProcessInfo.processInfo.processIdentifier);env["BISTRO_METRICS_ONLY"]="1";env["PYTHONPATH"]=source+":"+source+"/local_mlx";p.environment=env
        let input=Pipe(),output=Pipe();p.standardInput=input;p.standardOutput=output;p.standardError=FileHandle.nullDevice;metricsInput=input.fileHandleForWriting;metricBytes=Data()
        output.fileHandleForReading.readabilityHandler={[weak self] f in let data=f.availableData;guard !data.isEmpty else{f.readabilityHandler=nil;return};DispatchQueue.main.async{self?.receiveMetrics(data)}}
        do{try p.run();metrics=p}catch{self.status.stringValue=error.localizedDescription}
    }
    func receiveMetrics(_ bytes:Data){
        metricBytes.append(bytes)
        while let end=metricBytes.firstIndex(of:10){let data=metricBytes.prefix(upTo:end);metricBytes.removeSubrange(...end);guard let d=(try? JSONSerialization.jsonObject(with:data)) as? [String:Any] else{continue}
            monitorView?.update(d)
        }
    }
    func windowWillClose(_ n:Notification){
        guard let w=n.object as? NSWindow,let name=dialogs.first(where:{$0.value === w})?.key else{return}
        if name=="native-monitor"{try? metricsInput?.close();metricsInput=nil;metrics=nil;monitorView=nil}
        if name=="nx-operation-dialog"{closedActivity=lastActivity;automaticActivity="";activityView=nil}
        if let component=components.values.first(where:{$0.elem==name}),let node=nodes[component.id] {
            func evict(_ node:Node){if let get=getters[node.id]{components[node.id]?.value=get()};mounted.removeValue(forKey:node.id);wrappers.removeValue(forKey:node.id);getters.removeValue(forKey:node.id);grids.removeValue(forKey:node.id);combos.removeValue(forKey:node.id);retained.removeValue(forKey:node.id);components[node.id]?.evictDetails();for child in node.children ?? []{evict(child)}}
            evict(node)
        }
        dialogs.removeValue(forKey:name);w.contentView=nil
        DispatchQueue.main.asyncAfter(deadline:.now()+0.2){malloc_zone_pressure_relief(nil,0)}
    }
    func sample(){
        let bytes=footprint();let total=ProcessInfo.processInfo.physicalMemory;let ram=Double(bytes)/1048576
        let runtime=(try? Data(contentsOf:settingsURL.appendingPathComponent("runtime-state.json"))).flatMap{try? JSONSerialization.jsonObject(with:$0) as? [String:Any]} ?? [:]
        telemetry.stringValue=String(format:"Interface %.1f MiB    ·    Mac %.0f GiB    ·    %@",ram,Double(total)/1073741824,string(runtime["repo"]).isEmpty ? "no model loaded" : string(runtime["repo"]))

    }
    func footprint()->UInt64{var info=task_vm_info_data_t();var count=mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size);let result=withUnsafeMutablePointer(to:&info){p in p.withMemoryRebound(to:integer_t.self,capacity:Int(count)){task_info(mach_task_self_,task_flavor_t(TASK_VM_INFO),$0,&count)}};return result==KERN_SUCCESS ? info.phys_footprint : 0}
    func capture(_ path:String){guard let v=(dialogs["native-monitor"]?.isVisible == true ? dialogs["native-monitor"] : window)?.contentView,let rep=v.bitmapImageRepForCachingDisplay(in:v.bounds) else{return};v.cacheDisplay(in:v.bounds,to:rep);try? rep.representation(using:.png,properties:[:])?.write(to:URL(fileURLWithPath:path))}
    func testPlan(){
        guard let path=ProcessInfo.processInfo.environment["BISTRO_NATIVE_TEST_PLAN"],let data=try? Data(contentsOf:URL(fileURLWithPath:path)),let plan=try? JSONSerialization.jsonObject(with:data) as? [String:Any] else{return}
        var steps=plan["steps"] as? [[String:Any]] ?? [];var receipts:[[String:Any]]=[]
        func next(){
            guard !steps.isEmpty else{
                let report:[String:Any] = ["samples":receipts,"components":components.count,"handlers":functions.count,"pending":pending.count,"python_running":worker?.isRunning == true]
                if let target=plan["report"] as? String,let d=try? JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys]){try? d.write(to:URL(fileURLWithPath:target))}
                if plan["quit"] as? Bool == true{NSApp.terminate(nil)};return
            }
            let step=steps.removeFirst()
            if let id=step["tab"] as? Int{select(id)}
            if step["monitor"] as? Bool == true{openMonitor(nil)}
            if let name=step["close"] as? String{dialogs[name]?.close()}
            if let values=step["values"] as? [String:Any]{for (key,value) in values{if let id=Int(key){components[id]?.value=value;apply(id,value)}}}
            if let edits=step["edits"] as? [[String:Any]]{for edit in edits{if let id=edit["id"] as? Int,let value=edit["value"]{let before=components[id]?.value ?? null;apply(id,value);if !NSObjectEqual(before,value){fire(id,"input")}}}}
            func finish(){if let marker=step["marker"] as? String{try? Data("ready".utf8).write(to:URL(fileURLWithPath:marker))};DispatchQueue.main.asyncAfter(deadline:.now()+(step["wait"] as? Double ?? 0.25)){
                let before=self.footprint()
                if let path=step["capture"] as? String{autoreleasepool{self.capture(path)}}
                let ids=step["inspect"] as? [Int] ?? []
                receipts.append(["tab":self.activeTab,"footprint_mib":Double(before)/1048576,"mounted":self.mounted.count,"callbacks":self.retained.values.reduce(0){$0+$1.count},"worker":self.worker?.isRunning == true,"helper":self.advisorProcess?.isRunning == true,"helper_pending":self.advisorPending.count,"status":self.status.stringValue,"values":Dictionary(uniqueKeysWithValues:ids.map{(String($0),self.components[$0]?.value ?? null)}),"properties":Dictionary(uniqueKeysWithValues:ids.map{(String($0),self.components[$0]?.props ?? [:])})]);next()
            }}
            if let aid=step["action"] as? Int{run(aid,done:finish)}else{finish()}
        }
        next()
    }
    func menu(){let main=NSMenu();let app=NSMenuItem();let m=NSMenu();m.addItem(withTitle:"Quit SLM Bistro",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q");app.submenu=m;main.addItem(app);let edit=NSMenuItem();let e=NSMenu(title:"Edit");for (t,a,k) in [("Cut",#selector(NSText.cut(_:)),"x"),("Copy",#selector(NSText.copy(_:)),"c"),("Paste",#selector(NSText.paste(_:)),"v"),("Select All",#selector(NSText.selectAll(_:)),"a")]{e.addItem(withTitle:t,action:a,keyEquivalent:k)};edit.submenu=e;main.addItem(edit);NSApp.mainMenu=main}
    func applicationShouldTerminateAfterLastWindowClosed(_ app:NSApplication)->Bool{true}
    func applicationShouldTerminate(_ sender:NSApplication)->NSApplication.TerminateReply{
        guard !(courseState["working"] as? [String:Any] ?? [:]).isEmpty else{return .terminateNow}
        let alert=NSAlert();alert.messageText="Unsaved Course changes";alert.informativeText="Save the Course before quitting, or discard its unsaved changes.";alert.addButton(withTitle:"Cancel");alert.addButton(withTitle:"Discard Changes")
        return alert.runModal() == .alertSecondButtonReturn ? .terminateNow : .terminateCancel
    }
    func applicationWillTerminate(_ n:Notification){stopWorker();try? metricsInput?.close();try? advisorInput?.close()}
}
func NSObjectEqual(_ a:Any,_ b:Any)->Bool{(a as? NSObject)?.isEqual(b) ?? false}
#if !NATIVE_MAP_TEST
@main struct BistroEntry {
    static func main(){let app=NSApplication.shared;let delegate=NativeApp();app.delegate=delegate;app.setActivationPolicy(.regular);app.run()}
}
#endif
