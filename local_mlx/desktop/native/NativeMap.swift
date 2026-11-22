// The same payload and projection used by bistro/ui/viz.py, rendered in AppKit.
// The map is created only when an atlas or manifold is actually displayed.
import AppKit

private struct MapVector {
    var x:Double; var y:Double; var z:Double
    static func - (a:Self,b:Self)->Self { Self(x:a.x-b.x,y:a.y-b.y,z:a.z-b.z) }
    var length:Double { sqrt(x*x+y*y+z*z) }
    static func read(_ value:Any?)->Self? {
        guard let values=value as? [NSNumber],values.count==3 else{return nil}
        let v=Self(x:values[0].doubleValue,y:values[1].doubleValue,z:values[2].doubleValue)
        return v.x.isFinite && v.y.isFinite && v.z.isFinite ? v : nil
    }
}
private struct MapPoint {
    let index:Int;let xyz:MapVector;let presence:Double;let radius:CGFloat
    let title:String;let info:String;let label:String;let color:NSColor
}
private struct MapNode {let index:Int;let xyz:MapVector;let color:NSColor}
private struct MapProjection {let index:Int;let point:NSPoint;let depth:Double}
private struct MapHit:Equatable {let kind:String;let index:Int}

private let mapPalette:[UInt32] = [0x3ecfe0,0xf0a848,0xb39df1,0x3fd07f,0xff6b5e,0xc9a227,0xe9e6dd,0x5aa9ff,0xe07ab8,0x9fd356]
private func mapColor(_ hex:UInt32)->NSColor {
    NSColor(srgbRed:CGFloat((hex>>16)&255)/255,green:CGFloat((hex>>8)&255)/255,blue:CGFloat(hex&255)/255,alpha:1)
}
private func mapColor(_ raw:Any?,fallback:NSColor)->NSColor {
    guard let s=raw as? String,s.hasPrefix("#"),s.count==7,let n=UInt32(s.dropFirst(),radix:16) else{return fallback}
    return mapColor(n)
}
private func mapHue(_ v:MapVector,_ center:MapVector)->NSColor {
    let d=v-center,n=max(d.length,1e-20)
    return NSColor(srgbRed:CGFloat(max(0,min(1,0.5+0.5*d.x/n))),green:CGFloat(max(0,min(1,0.5+0.5*d.y/n))),blue:CGFloat(max(0,min(1,0.5+0.5*d.z/n))),alpha:1)
}

final class NativeMapCanvas:NSView {
    private let payload:[String:Any]
    private var points:[MapPoint]=[];private var nodes:[MapNode]=[]
    private var center=MapVector(x:0,y:0,z:0);private var radius=1.0
    private var projected:[MapProjection]=[];private var nodeProjected:[MapProjection]=[]
    private var selected:MapHit?;private var hovered:MapHit?;private var mouse:NSPoint?
    private var start:NSPoint?;private var last:NSPoint?;private var moved=false
    private var tracking:NSTrackingArea?;private var timer:Timer?
    var yaw=0.7,pitch = -0.32,zoom=1.0,query="",showLattice=true,spinning=false
    var onDescription:((String)->Void)?;var onChoose:(([String:Any])->Void)?
    override var isFlipped:Bool{true}
    override var acceptsFirstResponder:Bool{true}

    init(_ payload:[String:Any]) {
        self.payload=payload;super.init(frame:.zero)
        translatesAutoresizingMaskIntoConstraints=false;wantsLayer=true
        layer?.borderWidth=1;layer?.borderColor=line.cgColor
        setAccessibilityLabel("Three-dimensional map; drag or use arrow keys to rotate")
        spinning=payload["spin"] as? Bool == true
        let rawPoints=(payload["points"] as? [[String:Any]] ?? []).compactMap{p -> ([String:Any],MapVector)? in
            guard let v=MapVector.read(p["xyz"]) else{return nil};return (p,v)
        }
        let rawNodes=(payload["nodes"] as? [[String:Any]] ?? []).compactMap{p -> ([String:Any],MapVector)? in
            guard let v=MapVector.read(p["xyz"]) else{return nil};return (p,v)
        }
        let frame=(payload["fit"] as? String == "nodes" && rawNodes.count>1) ? rawNodes.map{$0.1} : rawPoints.map{$0.1}
        if !frame.isEmpty {
            let n=Double(frame.count)
            center=MapVector(x:frame.reduce(0){$0+$1.x}/n,y:frame.reduce(0){$0+$1.y}/n,z:frame.reduce(0){$0+$1.z}/n)
            let distances=frame.map{($0-center).length}.sorted()
            radius=max(1e-6,distances[min(distances.count-1,Int(Double(distances.count)*0.98))]) * (payload["fit"] as? String == "nodes" ? 1.25 : 1)
        }
        points=rawPoints.map{p,v in
            let group=(p["g"] as? NSNumber)?.intValue
            let fallback=group.map{mapColor(mapPalette[(($0 % mapPalette.count)+mapPalette.count)%mapPalette.count])} ?? mapHue(v,center)
            return MapPoint(index:(p["i"] as? NSNumber)?.intValue ?? 0,xyz:v,presence:(p["n"] as? NSNumber)?.doubleValue ?? 1,radius:CGFloat((p["r"] as? NSNumber)?.doubleValue ?? 2.1),title:string(p["t"]),info:string(p["info"]),label:string(p["lab"]),color:mapColor(p["col"],fallback:fallback))
        }
        nodes=rawNodes.map{p,v in MapNode(index:(p["k"] as? NSNumber)?.intValue ?? 0,xyz:v,color:mapHue(v,center))}
    }
    required init?(coder:NSCoder){fatalError()}
    deinit{timer?.invalidate()}
    var pointCount:Int{points.count}
    var hasNodes:Bool{!nodes.isEmpty}
    override func viewDidMoveToWindow(){super.viewDidMoveToWindow();updateTimer()}
    func updateTimer(){
        timer?.invalidate();timer=nil
        guard spinning,window != nil,!UserDefaults.standard.bool(forKey:"native-still") else{return}
        timer=Timer.scheduledTimer(withTimeInterval:1.0/30,repeats:true){[weak self] _ in
            guard let self=self,self.window?.isVisible == true,!self.isHiddenOrHasHiddenAncestor,!self.visibleRect.isEmpty else{return}
            if self.start == nil{self.yaw += 0.00035*1000/30;self.needsDisplay=true}
        }
    }
    func reset(){yaw=0.7;pitch = -0.32;zoom=1;needsDisplay=true}
    func scale(_ factor:Double){zoom=max(0.25,min(8,zoom*factor));needsDisplay=true}
    func filter(_ text:String){query=text.trimmingCharacters(in:.whitespacesAndNewlines).lowercased();needsDisplay=true}
    private func visible(_ p:MapPoint)->Bool{query.isEmpty || p.title.lowercased().contains(query) || String(p.index)==query}
    private func project(_ v:MapVector)->(NSPoint,Double) {
        let p=v-center,cy=cos(yaw),sy=sin(yaw),cp=cos(pitch),sp=sin(pitch)
        let x=cy*p.x+sy*p.z,z = -sy*p.x+cy*p.z,y=cp*p.y-sp*z,depth=sp*p.y+cp*z
        let scale=Double(min(bounds.width,bounds.height))*0.40*zoom/radius
        return (NSPoint(x:Double(bounds.midX)+x*scale,y:Double(bounds.midY)-y*scale),depth)
    }
    private func stroke(_ a:NSPoint,_ b:NSPoint,_ color:NSColor,_ width:CGFloat=1){
        color.setStroke();let path=NSBezierPath();path.lineWidth=width;path.move(to:a);path.line(to:b);path.stroke()
    }
    private func circle(_ p:NSPoint,_ r:CGFloat,_ color:NSColor,stroke:NSColor?=nil,width:CGFloat=1){
        let path=NSBezierPath(ovalIn:NSRect(x:p.x-r,y:p.y-r,width:r*2,height:r*2));color.setFill();path.fill()
        if let stroke=stroke{stroke.setStroke();path.lineWidth=width;path.stroke()}
    }
    private func drawText(_ text:String,_ at:NSPoint,_ color:NSColor,_ face:NSFont){
        (text as NSString).draw(at:at,withAttributes:[.font:face,.foregroundColor:color])
    }
    override func draw(_ dirtyRect:NSRect){
        NSColor(srgbRed:0.075,green:0.078,blue:0.085,alpha:1).setFill();bounds.fill()
        guard !points.isEmpty else{
            let message=string(payload["message"]).isEmpty ? "Nothing to map yet" : string(payload["message"])
            let size=(message as NSString).size(withAttributes:[.font:font()]);drawText(message,NSPoint(x:bounds.midX-size.width/2,y:bounds.midY-size.height/2),ink.withAlphaComponent(0.65),font());return
        }
        let ymin=points.map{$0.xyz.y}.min() ?? 0,fy=ymin-0.35*radius,pad=0.08*radius
        let xmin=points.map{$0.xyz.x}.min() ?? 0,xmax=points.map{$0.xyz.x}.max() ?? 0
        let zmin=points.map{$0.xyz.z}.min() ?? 0,zmax=points.map{$0.xyz.z}.max() ?? 0
        let corners=[MapVector(x:xmin-pad,y:fy,z:zmin-pad),MapVector(x:xmax+pad,y:fy,z:zmin-pad),MapVector(x:xmax+pad,y:fy,z:zmax+pad),MapVector(x:xmin-pad,y:fy,z:zmax+pad)].map{project($0).0}
        let floor=NSBezierPath();floor.move(to:corners[0]);for p in corners.dropFirst(){floor.line(to:p)};floor.close();ink.withAlphaComponent(0.045).setFill();floor.fill();ink.withAlphaComponent(0.1).setStroke();floor.stroke()
        for p in points {let s=project(MapVector(x:p.xyz.x,y:fy,z:p.xyz.z)).0;NSColor.black.withAlphaComponent(CGFloat((0.10*p.presence+0.02)*0.5)).setFill();NSRect(x:s.x-1,y:s.y-1,width:2,height:2).fill()}
        projected=points.map{p in let (s,z)=project(p.xyz);return MapProjection(index:p.index,point:s,depth:z)}.sorted{$0.depth<$1.depth}
        let pointByIndex=Dictionary(points.map{($0.index,$0)},uniquingKeysWith:{$1})
        let projectionByIndex=Dictionary(projected.map{($0.index,$0)},uniquingKeysWith:{$1})
        for e in payload["edges"] as? [[Int]] ?? [] where e.count>=2 {
            if let a=projectionByIndex[e[0]],let b=projectionByIndex[e[1]]{stroke(a.point,b.point,mapColor(0xc9a227).withAlphaComponent(0.35))}
        }
        for p in projected {guard let item=pointByIndex[p.index] else{continue};let opacity=visible(item) ? 1.0 : 0.12
            circle(p.point,item.radius*2.4,item.color.withAlphaComponent(CGFloat(max(0,min(1,(0.08*item.presence+0.02)*opacity)))))
            circle(p.point,item.radius,item.color.withAlphaComponent(CGFloat(max(0,min(1,(0.25+0.75*item.presence)*opacity)))))
            if payload["labels"] as? Bool == true,!item.label.isEmpty,visible(item){drawText(item.label,NSPoint(x:p.point.x+5,y:p.point.y-12),ink.withAlphaComponent(0.78),mono(11))}
        }
        nodeProjected=nodes.map{n in let (s,z)=project(n.xyz);return MapProjection(index:n.index,point:s,depth:z)}
        if showLattice && !nodes.isEmpty {
            let rows=(payload["rows"] as? NSNumber)?.intValue ?? 0,cols=(payload["cols"] as? NSNumber)?.intValue ?? 0
            if rows>0 && cols>0 {
                for n in nodeProjected {let r=n.index/cols,c=n.index%cols
                    for (rr,cc) in [(r,c+1),(r+1,c)] where rr<rows && cc<cols {
                        let offset=rr*cols+cc;if offset>=0 && offset<nodeProjected.count{stroke(n.point,nodeProjected[offset].point,mapColor(0xc9a227).withAlphaComponent(0.75),1.3)}
                    }
                }
            }else if nodeProjected.count>1{for i in 1..<nodeProjected.count{stroke(nodeProjected[i-1].point,nodeProjected[i].point,mapColor(0xc9a227).withAlphaComponent(0.75),1.3)}}
            for (n,p) in zip(nodes,nodeProjected){circle(p.point,5,n.color,stroke:mapColor(0xc9a227),width:1.5)}
        }
        for (hit,color) in [(selected,mapColor(0xff6b5e)),(hovered,ink)] {
            guard let hit=hit,let p=(hit.kind=="node" ? nodeProjected : projected).first(where:{$0.index==hit.index}) else{continue}
            let path=NSBezierPath(ovalIn:NSRect(x:p.point.x-9,y:p.point.y-9,width:18,height:18));path.lineWidth=2;color.setStroke();path.stroke()
        }
        let origin=project(center).0,axes=payload["axes"] as? [String] ?? ["u1","u2","u3"]
        for i in 0..<3 {var v=center;if i==0{v.x += radius*0.28}else if i==1{v.y += radius*0.28}else{v.z += radius*0.28}
            let p=project(v).0,color=mapColor([0x3ecfe0,0xb39df1,0xf0a848][i]);stroke(origin,p,color.withAlphaComponent(0.53));drawText(i<axes.count ? axes[i] : "",NSPoint(x:p.x+3,y:p.y-12),color,font("BistroNeueral-Regular",11))
        }
    }
    private func nearest(_ p:NSPoint)->MapHit? {
        func best(_ candidates:[MapProjection],_ limit:CGFloat)->MapProjection? {
            candidates.filter{hypot($0.point.x-p.x,$0.point.y-p.y)<limit}.min{hypot($0.point.x-p.x,$0.point.y-p.y)<hypot($1.point.x-p.x,$1.point.y-p.y)}
        }
        if showLattice,let n=best(nodeProjected,12){return MapHit(kind:"node",index:n.index)}
        let visibleIDs=Set(points.filter{visible($0)}.map{$0.index})
        if let hit=best(projected.filter{visibleIDs.contains($0.index)},10){return MapHit(kind:"point",index:hit.index)}
        return nil
    }
    private func describe(_ h:MapHit?)->String {
        guard let h=h else{return string(payload["hint"]).isEmpty ? "Hover or tap a point." : string(payload["hint"])}
        if h.kind=="node" {let cols=max(1,(payload["cols"] as? NSNumber)?.intValue ?? 1);return "Waypoint \(h.index) · lattice row \(h.index/cols+1), column \(h.index%cols+1)"}
        guard let p=points.first(where:{$0.index==h.index}) else{return ""}
        return (p.title.isEmpty ? "#\(p.index)" : p.title)+(p.info.isEmpty ? "" : "\n"+p.info)
    }
    private func choose(_ h:MapHit?){
        guard let h=h else{return};selected=h;onDescription?(describe(h));needsDisplay=true
        onChoose?(["key":string(payload["key"]),"kind":h.kind,"index":h.index,"t":Date().timeIntervalSince1970*1000])
    }
    override func updateTrackingAreas(){super.updateTrackingAreas();if let tracking=tracking{removeTrackingArea(tracking)}
        let t=NSTrackingArea(rect:.zero,options:[.activeInKeyWindow,.mouseMoved,.mouseEnteredAndExited,.inVisibleRect],owner:self,userInfo:nil);addTrackingArea(t);tracking=t
    }
    override func mouseDown(with event:NSEvent){window?.makeFirstResponder(self);let p=convert(event.locationInWindow,from:nil);start=p;last=p;moved=false}
    override func mouseDragged(with event:NSEvent){guard let start=start,let previous=last else{return};let p=convert(event.locationInWindow,from:nil)
        if !moved && hypot(p.x-start.x,p.y-start.y)<5{return}
        yaw += Double(p.x-previous.x)*0.008;pitch=max(-1.5,min(1.5,pitch+Double(p.y-previous.y)*0.008));last=p;moved=true;needsDisplay=true
    }
    override func mouseUp(with event:NSEvent){let p=convert(event.locationInWindow,from:nil);if !moved{choose(nearest(p))};start=nil;last=nil;needsDisplay=true}
    override func mouseMoved(with event:NSEvent){mouse=convert(event.locationInWindow,from:nil);let h=mouse.flatMap{nearest($0)};if h != hovered{hovered=h;onDescription?(describe(h ?? selected));needsDisplay=true}}
    override func mouseExited(with event:NSEvent){mouse=nil;hovered=nil;onDescription?(describe(selected));needsDisplay=true}
    override func scrollWheel(with event:NSEvent){scale(exp(Double(event.scrollingDeltaY)*0.01))}
    override func keyDown(with event:NSEvent){switch event.keyCode{
        case 123:yaw -= 0.15;case 124:yaw += 0.15;case 125:pitch=min(1.5,pitch+0.15);case 126:pitch=max(-1.5,pitch-0.15)
        case 115:reset();case 36:choose(hovered);default:
            if event.characters=="+" || event.characters=="="{scale(1.4)}else if event.characters=="-"{scale(1/1.4)}else{super.keyDown(with:event)}
        };needsDisplay=true
    }
}

final class NativeMap:NSStackView,NSTextFieldDelegate {
    let canvas:NativeMapCanvas;private let hint=label("",12);private var actions:[Click]=[]
    static func payload(in raw:String)->[String:Any]? {
        guard raw.contains("nx-mv-data"),let regex=try? NSRegularExpression(pattern:#"(?is)<script\b[^>]*class=["']nx-mv-data["'][^>]*>(.*?)</script>"#),
              let m=regex.firstMatch(in:raw,range:NSRange(raw.startIndex...,in:raw)),let range=Range(m.range(at:1),in:raw),
              let data=String(raw[range]).data(using:.utf8) else{return nil}
        return (try? JSONSerialization.jsonObject(with:data)) as? [String:Any]
    }
    init(payload:[String:Any],search:Bool,onChoose:@escaping(String,[String:Any])->Void){
        canvas=NativeMapCanvas(payload);super.init(frame:.zero);orientation = .vertical;alignment = .leading;spacing=7;translatesAutoresizingMaskIntoConstraints=false
        let title=label(string(payload["title"]).isEmpty ? "Manifold" : string(payload["title"]),16);title.font=font("BebasNeue-Regular",18);addArrangedSubview(title)
        if !string(payload["subtitle"]).isEmpty {let sub=label(string(payload["subtitle"]),11);sub.font=mono(11);sub.textColor=ink.withAlphaComponent(0.7);addArrangedSubview(sub)}
        let tools=stack(.horizontal,5);tools.alignment = .centerY
        if search{let field=NSTextField();field.placeholderString="filter: id or text…";field.font=mono(11);field.delegate=self;field.widthAnchor.constraint(greaterThanOrEqualToConstant:120).isActive=true;tools.addArrangedSubview(field)}
        func control(_ name:String,_ tooltip:String,_ action:@escaping()->Void){let b=BistroButton(title:name,target:nil,action:nil);b.font=font();b.toolTip=tooltip;let c=Click(action);actions.append(c);b.target=c;b.action=#selector(Click.fire);tools.addArrangedSubview(b)}
        if canvas.hasNodes{control("Lattice","Show or hide the lattice"){[weak canvas] in canvas?.showLattice.toggle();canvas?.needsDisplay=true}}
        control("Spin","Start or stop rotation"){[weak canvas] in guard let canvas=canvas else{return};canvas.spinning.toggle();canvas.updateTimer()}
        control("Reset","Reset rotation and zoom"){[weak canvas] in canvas?.reset()}
        control("−","Zoom out"){[weak canvas] in canvas?.scale(1/1.4)}
        control("+","Zoom in"){[weak canvas] in canvas?.scale(1.4)}
        let help=string(payload["help"]).isEmpty ? "Drag to rotate · wheel or −/+ to zoom · hover for readings · click to select." : string(payload["help"])
        control("ⓘ",help){}
        addArrangedSubview(tools);addArrangedSubview(canvas);canvas.widthAnchor.constraint(equalTo:widthAnchor).isActive=true
        canvas.heightAnchor.constraint(equalToConstant:min(540,max(300,(NSScreen.main?.visibleFrame.height ?? 800)*0.48))).isActive=true
        let legend=payload["legend"] as? [[String:Any]] ?? []
        if !legend.isEmpty {let text=NSMutableAttributedString();for (i,item) in legend.enumerated(){let group=(item["g"] as? NSNumber)?.intValue ?? i
            let fallback=mapColor(mapPalette[((group%mapPalette.count)+mapPalette.count)%mapPalette.count]);text.append(NSAttributedString(string:"● ",attributes:[.foregroundColor:mapColor(item["col"],fallback:fallback),.font:mono(10)]));text.append(NSAttributedString(string:string(item["t"])+"   ",attributes:[.foregroundColor:ink.withAlphaComponent(0.7),.font:mono(10)]))}
            let field=NSTextField(wrappingLabelWithString:"");field.attributedStringValue=text;addArrangedSubview(field);field.widthAnchor.constraint(equalTo:widthAnchor).isActive=true
        }
        hint.stringValue=string(payload["hint"]).isEmpty ? "Hover or tap a point." : string(payload["hint"]);addArrangedSubview(hint);hint.widthAnchor.constraint(equalTo:widthAnchor).isActive=true
        if canvas.pointCount>0 {let count=label("\(canvas.pointCount) shown"+(payload["total"] != nil ? " / "+string(payload["total"]) : "")+" "+(string(payload["unit"]).isEmpty ? "points" : string(payload["unit"])),11);count.font=mono(11);count.textColor=ink.withAlphaComponent(0.7);addArrangedSubview(count)}
        canvas.onDescription={[weak self] text in self?.hint.stringValue=text}
        canvas.onChoose={value in let target=string(payload["target"]);if !target.isEmpty{onChoose(target,value)}}
    }
    required init?(coder:NSCoder){fatalError()}
    func controlTextDidChange(_ notification:Notification){if let field=notification.object as? NSTextField{canvas.filter(field.stringValue)}}
}
